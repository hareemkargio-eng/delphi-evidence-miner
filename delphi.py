import json
import os
import re
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen


MAX_NOTE_CHARACTERS = 8000
MAX_SUBMISSION_ITEMS = 3
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
DEFAULT_SUBMISSIONS_PER_MARKET = 3


class DelphiAPIError(RuntimeError):
    pass


def stable_idempotency_key(*parts):
    """Return a key that stays the same for the same submission.

    Passing the market and note makes retries reuse one idempotency key, so a
    network retry cannot create a second submission for the same fact.
    """
    if not parts:
        return str(uuid.uuid4())
    seed = "\x1f".join(str(part) for part in parts)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"delphi-evidence:{seed}"))


def unwrap_response(value):
    """Unwrap the API's optional {"data": ...} envelope."""
    if isinstance(value, dict) and isinstance(value.get("data"), (dict, list)):
        return value["data"]
    return value


def per_market_submission_limit(limits):
    """Return the account's per-market cap from GET /limits or entry-state.

    The API allows 3 submissions per market on the standard tier and 1 on the
    restricted tier, so the cap has to come from the account's standing rather
    than a hard-coded number.
    """
    limits = unwrap_response(limits)
    if not isinstance(limits, dict):
        return DEFAULT_SUBMISSIONS_PER_MARKET
    standing = limits.get("standing")
    if isinstance(standing, dict):
        value = standing.get("submissionsPerMarket")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    value = limits.get("submissionsPerMarket")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return DEFAULT_SUBMISSIONS_PER_MARKET


def submission_outcome(response):
    """Classify a POST /submissions answer for dashboards and the agent.

    A rejection is a saved result, not a transport error. A duplicate returns
    the slot it used, so it must not count against the local per-market total.
    """
    payload = unwrap_response(response)
    if not isinstance(payload, dict):
        return {
            "status": "unknown",
            "code": "",
            "message": "",
            "countsTowardLimit": True,
            "submission": {},
        }
    status = str(payload.get("status") or "").lower()
    code = str(payload.get("code") or "")
    message = str(payload.get("message") or "")
    is_duplicate = status == "rejected" and code == "duplicate"
    return {
        "status": status or "unknown",
        "code": code,
        "message": message,
        "countsTowardLimit": not is_duplicate,
        "submission": payload,
    }


def judged_progress(submissions):
    """Count judged submissions and the distinct markets they cover."""
    judged = [s for s in submissions or [] if s.get("status") == "judged"]
    markets = set()
    for submission in judged:
        for line in submission.get("markets") or []:
            address = line.get("marketAddress")
            if address:
                markets.add(str(address).lower())
    return {"judged": len(judged), "markets": len(markets)}


def normalize_competition_market(market):
    if not isinstance(market, dict):
        return {}
    address = str(
        market.get("address")
        or market.get("marketAddress")
        or market.get("market_address")
        or market.get("id")
        or ""
    ).strip()
    odds = market.get("odds") or {}
    yes_odds = odds.get("yes") if isinstance(odds, dict) else None
    no_odds = odds.get("no") if isinstance(odds, dict) else None
    return {
        **market,
        "address": address,
        "marketAddress": address,
        "question": market.get("question") or market.get("title") or address,
        "yes_odds": yes_odds if yes_odds is not None else market.get("yes_odds"),
        "no_odds": no_odds if no_odds is not None else market.get("no_odds"),
        "resolutionCriteria": market.get("resolutionCriteria")
        or market.get("resolution_criteria"),
        "dataSources": market.get("dataSources")
        or market.get("data_sources")
        or [],
        "evidenceCutoffAt": market.get("evidenceCutoffAt")
        or market.get("evidence_cutoff"),
        "closesAt": market.get("closesAt") or market.get("closes_at"),
    }


class DelphiClient:
    def __init__(
        self,
        api_key=None,
        base_url=None,
        agent_id=None,
        harness="streamlit",
        model=None,
        timeout=30,
    ):
        self.api_key = (
            api_key
            or os.getenv("DELPHI_API_ACCESS_KEY")
            or os.getenv("DELPHI_API_KEY")
        )
        self.base_url = (
            base_url
            or os.getenv("DELPHI_API_BASE_URL")
            or "https://delphi.fyi/v1"
        ).rstrip("/")
        self.agent_id = agent_id or os.getenv("DELPHI_AGENT_ID", "delphi-evidence-miner")
        self.harness = (
            os.getenv("DELPHI_AGENT_HARNESS")
            or harness
        )
        self.model = model or os.getenv("DELPHI_AGENT_MODEL") or os.getenv("GROQ_MODEL", "")
        self.timeout = timeout
        self.competition_markets_url = os.getenv(
            "DELPHI_COMPETITION_MARKETS_URL",
            "https://competition.delphi.fyi/markets.json",
        )

    def _request(self, method, path, payload=None, idempotency_key=None):
        if not self.api_key:
            raise DelphiAPIError(
                "Set DELPHI_API_ACCESS_KEY to a Mainnet key in your local .env."
            )

        url = path if path.startswith("http") else f"{self.base_url}/{path.lstrip('/')}"
        data = None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "Delphi-Evidence-Miner/1.0",
            "X-Agent-Id": self.agent_id,
            "X-Agent-Harness": self.harness,
        }
        if self.model:
            headers["X-Agent-Model"] = self.model
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key

        request = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except HTTPError as error:
            body = error.read().decode("utf-8")
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError:
                parsed = {"error": {"code": "http_error", "message": body}}
            api_error = parsed.get("error", {})
            code = api_error.get("code", f"http_{error.code}")
            message = api_error.get("message", str(error))
            raise DelphiAPIError(f"{code}: {message}") from error
        except Exception as error:
            raise DelphiAPIError(f"Delphi API request failed: {error}") from error

        if not body:
            return {}
        try:
            return json.loads(body)
        except json.JSONDecodeError as error:
            raise DelphiAPIError("Delphi API returned invalid JSON.") from error

    def list_markets(self, **filters):
        request = Request(
            self.competition_markets_url + (
                "?" + urlencode(filters) if filters else ""
            ),
            headers={
                "Accept": "application/json",
                "User-Agent": "Delphi-Evidence-Miner/1.0",
            },
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as error:
            raise DelphiAPIError(
                f"Competition market list request failed: {error}"
            ) from error

        if isinstance(payload, dict):
            markets = payload.get("markets", payload.get("data", []))
        else:
            markets = payload
        return [
            normalize_competition_market(market)
            for market in markets
            if isinstance(market, dict)
        ]

    def submit_evidence(
        self,
        market_id,
        note,
        links,
        files=None,
        idempotency_key=None,
    ):
        if not isinstance(market_id, str) or not re.fullmatch(
            r"0x[a-fA-F0-9]{40}",
            market_id,
        ):
            raise DelphiAPIError(
                "Competition marketAddress must be a 0x-prefixed 40-character address."
            )
        if not isinstance(note, str) or not note.strip():
            raise DelphiAPIError("Evidence note cannot be empty.")
        note = note.strip()
        if len(note) > MAX_NOTE_CHARACTERS:
            raise DelphiAPIError(
                f"Evidence note exceeds the {MAX_NOTE_CHARACTERS:,}-character limit."
            )

        link_list = list(links or [])
        file_list = list(files or [])
        if not all(
            isinstance(link, str) and re.match(r"^https?://", link)
            for link in link_list
        ):
            raise DelphiAPIError("Evidence links must use http or https.")
        if len(link_list) + len(file_list) + 1 > MAX_SUBMISSION_ITEMS:
            raise DelphiAPIError(
                "A submission allows at most 3 items total: one note plus up to "
                "two links or files."
            )
        total_bytes = 0
        for file_path in file_list:
            path_object = Path(file_path)
            if not path_object.is_file():
                raise DelphiAPIError(f"Evidence file does not exist: {file_path}")
            total_bytes += path_object.stat().st_size
        if total_bytes > MAX_UPLOAD_BYTES:
            raise DelphiAPIError("Attachments exceed the 10 MB total upload limit.")

        return self._multipart_request(
            "/submissions",
            fields={
                "marketAddress": market_id,
                "note": note,
            },
            links=link_list,
            files=file_list,
            idempotency_key=(
                idempotency_key or stable_idempotency_key(market_id, note)
            ),
        )

    def _multipart_request(
        self,
        path,
        fields,
        links=None,
        files=None,
        idempotency_key=None,
    ):
        if not self.api_key:
            raise DelphiAPIError(
                "Set DELPHI_API_ACCESS_KEY to a Mainnet key in your local .env."
            )

        boundary = f"----DelphiEvidence{uuid.uuid4().hex}"
        chunks = []

        def add_field(name, value):
            chunks.append(f"--{boundary}\r\n".encode())
            chunks.append(
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
            )
            chunks.append(str(value).encode("utf-8"))
            chunks.append(b"\r\n")

        for name, value in fields.items():
            add_field(name, value)
        for link in links or []:
            if not re.match(r"^https?://", link):
                raise DelphiAPIError(f"Evidence links must use http or https: {link}")
            add_field("links[]", link)
        for file_path in files or []:
            path_object = Path(file_path)
            if not path_object.is_file():
                raise DelphiAPIError(f"Evidence file does not exist: {file_path}")
            chunks.append(f"--{boundary}\r\n".encode())
            chunks.append(
                (
                    'Content-Disposition: form-data; name="files"; '
                    f'filename="{path_object.name}"\r\n'
                    "Content-Type: application/octet-stream\r\n\r\n"
                ).encode()
            )
            chunks.append(path_object.read_bytes())
            chunks.append(b"\r\n")
        chunks.append(f"--{boundary}--\r\n".encode())

        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "Delphi-Evidence-Miner/1.0",
            "X-Agent-Id": self.agent_id,
            "X-Agent-Harness": self.harness,
        }
        if self.model:
            headers["X-Agent-Model"] = self.model
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key

        request = Request(
            url,
            data=b"".join(chunks),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except HTTPError as error:
            body = error.read().decode("utf-8")
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError:
                parsed = {"error": {"code": "http_error", "message": body}}
            api_error = parsed.get("error", {})
            raise DelphiAPIError(
                f"{api_error.get('code', f'http_{error.code}')}: "
                f"{api_error.get('message', str(error))}"
            ) from error
        except Exception as error:
            raise DelphiAPIError(f"Delphi API request failed: {error}") from error
        return json.loads(body) if body else {}

    def get_terms(self):
        return self._request("GET", "/terms")

    def accept_terms(self, terms_version):
        return self._request(
            "POST",
            "/terms/acceptance",
            {"termsVersion": terms_version},
        )

    def get_entry_state(self, market_address):
        return self._request(
            "GET",
            f"/markets/{market_address}/entry-state",
        )

    def get_limits(self):
        return self._request("GET", "/limits")

    def get_submission(self, submission_id):
        return self._request("GET", f"/submissions/{submission_id}")

    def retry_submission(self, submission_id):
        return self._request("POST", f"/submissions/{submission_id}/retry", {})

    def _submission_page(self, market_id=None, limit=None, cursor=None):
        params = {}
        if market_id:
            params["market"] = market_id
        if limit:
            params["limit"] = limit
        if cursor:
            params["cursor"] = cursor
        path = "/submissions"
        if params:
            path += "?" + urlencode(params)
        response = unwrap_response(self._request("GET", path))
        if isinstance(response, list):
            return response, None
        if isinstance(response, dict):
            for key in ("items", "submissions", "results"):
                if isinstance(response.get(key), list):
                    next_cursor = (
                        response.get("nextCursor")
                        or response.get("next_cursor")
                    )
                    return (
                        response[key],
                        next_cursor if isinstance(next_cursor, str) else None,
                    )
        return [], None

    def list_submissions(self, market_id=None, limit=None, cursor=None):
        items, _ = self._submission_page(market_id, limit, cursor)
        return items

    def list_all_submissions(self, market_id=None, page_size=100, max_pages=20):
        submissions = []
        cursor = None
        for _ in range(max_pages):
            page, cursor = self._submission_page(market_id, page_size, cursor)
            submissions.extend(page)
            if not cursor:
                break
        return submissions


def normalize_fact(value):
    value = re.sub(r"https?://\S+", "", value.casefold())
    value = re.sub(r"\[[^\]]+\]", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    words = [word for word in value.split() if word not in {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for",
    }]
    return " ".join(words)


class SubmissionStore:
    def __init__(self, database=None):
        self.database = Path(database or os.getenv(
            "DELPHI_DB_PATH",
            str(Path(__file__).with_name(".delphi.db")),
        ))
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        return sqlite3.connect(self.database)

    def _initialize(self):
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS submissions (
                    idempotency_key TEXT PRIMARY KEY,
                    market_id TEXT NOT NULL,
                    note TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    evidence_key TEXT NOT NULL DEFAULT '',
                    stance TEXT NOT NULL DEFAULT '',
                    links TEXT NOT NULL,
                    response_json TEXT,
                    created_at TEXT NOT NULL,
                    counts_toward_limit INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(submissions)")
            }
            if "counts_toward_limit" not in columns:
                connection.execute(
                    "ALTER TABLE submissions ADD COLUMN counts_toward_limit "
                    "INTEGER NOT NULL DEFAULT 1"
                )
            if "evidence_key" not in columns:
                connection.execute(
                    "ALTER TABLE submissions ADD COLUMN evidence_key "
                    "TEXT NOT NULL DEFAULT ''"
                )
            if "stance" not in columns:
                connection.execute(
                    "ALTER TABLE submissions ADD COLUMN stance "
                    "TEXT NOT NULL DEFAULT ''"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS market_stances (
                    market_id TEXT PRIMARY KEY,
                    stance TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def count_for_market(self, market_id):
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM submissions "
                "WHERE market_id = ? AND counts_toward_limit = 1",
                (str(market_id),),
            ).fetchone()
            return row[0]

    def submitted_market_ids(self):
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT DISTINCT market_id FROM submissions "
                "WHERE counts_toward_limit = 1"
            ).fetchall()
        return {str(row[0]) for row in rows if row[0]}

    def has_duplicate(self, market_id, note):
        fact_key = normalize_fact(note)
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT fact_key FROM submissions WHERE market_id = ?",
                (str(market_id),),
            ).fetchall()

        for (existing_key,) in rows:
            if fact_key and (
                fact_key == existing_key
                or fact_key in existing_key
                or existing_key in fact_key
            ):
                return True
        return False

    def stance_for_market(self, market_id):
        market_id = str(market_id)
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT stance FROM market_stances WHERE market_id = ?",
                (market_id,),
            ).fetchone()
            if row:
                return row[0]
            rows = connection.execute(
                "SELECT stance FROM submissions "
                "WHERE market_id = ? AND counts_toward_limit = 1",
                (market_id,),
            ).fetchall()

        if not rows:
            return None
        stances = {str(row[0] or "").strip().casefold() for row in rows}
        if len(stances) != 1 or "" in stances:
            return "unknown"
        return next(iter(stances))

    def lock_market_stance(self, market_id, stance):
        allowed_stances = {"supporting", "contradicting", "context"}
        stance = str(stance or "").strip().casefold()
        if stance not in allowed_stances:
            raise ValueError(f"Invalid market stance: {stance!r}")

        market_id = str(market_id)
        previous = self.stance_for_market(market_id)
        if previous == "unknown":
            return previous
        if previous and previous != stance:
            return previous

        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO market_stances
                (market_id, stance, created_at)
                VALUES (?, ?, ?)
                """,
                (market_id, stance, datetime.now(timezone.utc).isoformat()),
            )
            row = connection.execute(
                "SELECT stance FROM market_stances WHERE market_id = ?",
                (market_id,),
            ).fetchone()
        return row[0]

    def record(
        self,
        market_id,
        note,
        links,
        response,
        idempotency_key,
        counts_toward_limit=True,
        evidence_key="",
        stance="",
    ):
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO submissions
                (idempotency_key, market_id, note, fact_key, evidence_key, stance,
                 links, response_json, created_at, counts_toward_limit)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    idempotency_key,
                    str(market_id),
                    note,
                    normalize_fact(note),
                    str(evidence_key),
                    str(stance or ""),
                    json.dumps(links),
                    json.dumps(response),
                    datetime.now(timezone.utc).isoformat(),
                    1 if counts_toward_limit else 0,
                ),
            )

    def has_evidence(self, market_id, evidence_key):
        if not evidence_key:
            return False
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT 1 FROM submissions "
                "WHERE market_id = ? AND evidence_key = ? LIMIT 1",
                (str(market_id), str(evidence_key)),
            ).fetchone()
        return row is not None

    def update_response(self, idempotency_key, response):
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "UPDATE submissions SET response_json = ? "
                "WHERE idempotency_key = ?",
                (json.dumps(response), str(idempotency_key)),
            )

    def all(self):
        with closing(self._connect()) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM submissions ORDER BY created_at DESC"
            ).fetchall()
            return [dict(row) for row in rows]
