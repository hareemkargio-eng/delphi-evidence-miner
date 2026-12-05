import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from dotenv import load_dotenv
from groq import GroqError
from ddgs.exceptions import DDGSException

from delphi import (
    DEFAULT_SUBMISSIONS_PER_MARKET,
    MAX_NOTE_CHARACTERS,
    MAX_SUBMISSION_ITEMS,
    DelphiAPIError,
    DelphiClient,
    SubmissionStore,
    stable_idempotency_key,
    submission_outcome,
    unwrap_response,
)
from miner import (
    MAX_RESULTS_PER_SEARCH,
    analyze_evidence,
    build_evidence_pack,
    collect_evidence,
    groq_api_key,
    note_has_date,
)


ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
MAX_REQUEST_BYTES = 1_000_000


class EvidenceMinerHandler(BaseHTTPRequestHandler):
    server_version = "EvidenceMiner/1.0"

    def log_message(self, format_string, *args):
        print(f"[web] {self.address_string()} {format_string % args}")

    def do_HEAD(self):
        if urlparse(self.path).path not in {"/", "/index.html"}:
            self.send_error(404)
            return
        index_file = FRONTEND / "index.html"
        try:
            content_length = index_file.stat().st_size
        except OSError:
            self.send_error(500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(content_length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("Invalid request length.") from error
        if length < 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("Request body is too large.")
        raw_body = self.rfile.read(length)
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Request must contain valid JSON.") from error
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object.")
        return body

    def do_GET(self):
        path = urlparse(self.path).path
        client = DelphiClient(harness="web")

        if path == "/api/health":
            self.send_json(200, {
                "ok": True,
                "groqConfigured": bool(groq_api_key()),
                "serperConfigured": bool(os.getenv("SERPER_API_KEY")),
                "delphiConfigured": bool(
                    os.getenv("DELPHI_API_ACCESS_KEY")
                    or os.getenv("DELPHI_API_KEY")
                ),
            })
            return

        try:
            if path == "/api/markets":
                self.send_json(200, {"markets": client.list_markets()})
            elif path == "/api/terms":
                self.send_json(200, unwrap_response(client.get_terms()))
            elif path == "/api/limits":
                self.send_json(200, unwrap_response(client.get_limits()))
            elif path == "/api/submissions":
                self.send_json(
                    200,
                    unwrap_response(client.list_submissions(limit=100)),
                )
            elif path.startswith("/api/markets/") and path.endswith("/entry-state"):
                market_address = unquote(
                    path[len("/api/markets/"):-len("/entry-state")].strip("/")
                )
                if not re.fullmatch(r"0x[a-fA-F0-9]{40}", market_address):
                    self.send_json(400, {"error": "Invalid market address."})
                    return
                self.send_json(
                    200,
                    unwrap_response(client.get_entry_state(market_address)),
                )
            elif path == "/" or path == "/index.html":
                self.serve_frontend()
            else:
                self.send_json(404, {"error": "Not found."})
        except DelphiAPIError as error:
            self.send_json(502, {"error": str(error)})
        except OSError as error:
            self.send_json(502, {"error": f"Network request failed: {error}"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self.read_json()
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
            return

        client = DelphiClient(harness="web")
        if path == "/api/research":
            query = body.get("query")
            count = body.get("max_results", MAX_RESULTS_PER_SEARCH)
            if not isinstance(query, str) or not query.strip():
                self.send_json(400, {"error": "Enter a market question to research."})
                return
            if not isinstance(count, int) or not 1 <= count <= 10:
                self.send_json(400, {"error": "max_results must be between 1 and 10."})
                return
            if not groq_api_key():
                self.send_json(400, {"error": "Set GROQ_API_KEY in your local .env."})
                return
            try:
                evidence = collect_evidence(query.strip(), count)
                analysis = analyze_evidence(query.strip(), evidence)
                self.send_json(
                    200,
                    build_evidence_pack(query.strip(), evidence, analysis),
                )
            except (DDGSException, GroqError, OSError, RuntimeError, ValueError) as error:
                self.send_json(502, {"error": f"Research failed: {error}"})
            return

        if path == "/api/terms/acceptance":
            if body.get("confirmed") is not True:
                self.send_json(400, {
                    "error": "Confirm that you read the terms before accepting."
                })
                return
            version = body.get("termsVersion")
            if not isinstance(version, str) or not version:
                self.send_json(400, {"error": "A terms version is required."})
                return
            try:
                self.send_json(
                    200,
                    unwrap_response(client.accept_terms(version)),
                )
            except DelphiAPIError as error:
                self.send_json(502, {"error": str(error)})
            return

        if path == "/api/submit":
            self.handle_submission(client, body)
            return

        self.send_json(404, {"error": "Not found."})

    def handle_submission(self, client, body):
        market_address = body.get("marketAddress")
        note = body.get("note")
        links = body.get("links", [])
        if not isinstance(market_address, str) or not re.fullmatch(
            r"0x[a-fA-F0-9]{40}",
            market_address,
        ):
            self.send_json(400, {"error": "Select a valid competition market."})
            return
        if not isinstance(note, str) or not note.strip():
            self.send_json(400, {"error": "Write a sourced evidence note first."})
            return
        if not isinstance(links, list) or not all(
            isinstance(link, str) and re.match(r"^https?://", link)
            for link in links
        ):
            self.send_json(400, {"error": "Source links must be valid HTTP or HTTPS URLs."})
            return
        note = note.strip()
        if len(note) > MAX_NOTE_CHARACTERS:
            self.send_json(400, {
                "error": f"Evidence note exceeds {MAX_NOTE_CHARACTERS:,} characters."
            })
            return
        if not note_has_date(note):
            self.send_json(400, {
                "error": (
                    "Include a date in the note (for example 2026-12-01) so the "
                    "fact is verifiable."
                )
            })
            return
        if len(links) + 1 > MAX_SUBMISSION_ITEMS:
            self.send_json(
                400,
                {"error": "A submission allows at most 3 items total: note and links."},
            )
            return

        try:
            terms = unwrap_response(client.get_terms()) or {}
            if not terms.get("acceptedAt"):
                self.send_json(403, {
                    "error": "Read and accept Delphi's current terms before submitting.",
                    "terms": terms,
                })
                return

            entry = unwrap_response(client.get_entry_state(market_address)) or {}
            if not entry.get("canSubmit", False):
                self.send_json(403, {
                    "error": (
                        "Delphi says this market cannot accept a submission "
                        f"({entry.get('reason', 'unknown reason')})."
                    ),
                    "entryState": entry,
                })
                return
            remaining = entry.get("remainingOnMarket")
            if isinstance(remaining, int) and not isinstance(remaining, bool):
                if remaining <= 0:
                    self.send_json(429, {
                        "error": "Delphi reports no submissions left on this market."
                    })
                    return

            standing_limit = (entry.get("standing") or {}).get(
                "submissionsPerMarket"
            )
            market_limit = (
                standing_limit
                if isinstance(standing_limit, int)
                and not isinstance(standing_limit, bool)
                else DEFAULT_SUBMISSIONS_PER_MARKET
            )
            store = SubmissionStore()
            if market_limit <= 0 or (
                store.count_for_market(market_address) >= market_limit
            ):
                self.send_json(429, {
                    "error": (
                        "No submissions remain on this market "
                        f"({market_limit} per market)."
                    )
                })
                return
            if store.has_duplicate(market_address, note):
                self.send_json(409, {
                    "error": "This note appears to duplicate a local submission."
                })
                return

            key = stable_idempotency_key(market_address, note)
            result = client.submit_evidence(
                market_address,
                note,
                links,
                idempotency_key=key,
            )
            outcome = submission_outcome(result)
            store.record(
                market_address,
                note,
                links,
                result,
                key,
                counts_toward_limit=outcome["countsTowardLimit"],
            )
            self.send_json(200, {
                "receipt": result,
                "outcome": {
                    "status": outcome["status"],
                    "code": outcome["code"],
                    "message": outcome["message"],
                    "countsTowardLimit": outcome["countsTowardLimit"],
                },
            })
        except DelphiAPIError as error:
            self.send_json(502, {"error": str(error)})

    def serve_frontend(self):
        index_file = FRONTEND / "index.html"
        try:
            content = index_file.read_bytes()
        except OSError as error:
            self.send_json(500, {"error": f"Frontend file unavailable: {error}"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)


def main():
    load_dotenv(ROOT / ".env")
    host = os.getenv("WEB_HOST", "127.0.0.1")
    try:
        port = int(os.getenv("WEB_PORT", "8080"))
    except ValueError:
        raise SystemExit("WEB_PORT must be a port number, for example 8080.")
    if not 1 <= port <= 65535:
        raise SystemExit("WEB_PORT must be between 1 and 65535.")
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("For safety, web_app.py only binds to localhost.")

    server = ThreadingHTTPServer((host, port), EvidenceMinerHandler)
    print(f"Evidence Miner web frontend: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Evidence Miner web frontend.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
