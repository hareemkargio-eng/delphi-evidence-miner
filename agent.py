"""Autonomous Delphi evidence agent.

This is the unattended competition loop. The Streamlit app and the standalone
web frontend stay interactive dashboards; this module picks markets, researches
dated facts, and submits them within the account's limits.

    py agent.py                     # research and submit automatically
    py agent.py --dry-run           # research and show the plan only
    py agent.py --max-submissions 3 --market 0x...
    py agent.py --watch --interval-minutes 30  # keep running

Delphi's rules that this loop enforces:

* each submission holds at most 3 items in total (note + each link + each file);
* 3 submissions per market, or 1 while the account is on the Restricted tier;
* the hourly and daily caps come from GET /limits, not from local counters;
* evidence must be dated, sourced, and self-contained in the note because the
  judge only reads the payload and tries each link once;
* a duplicate returns its slot, so it must not consume the local budget.

Terms are never accepted automatically: a human must accept them first.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from delphi import (
    DelphiAPIError,
    DelphiClient,
    SubmissionStore,
    judged_progress,
    normalize_competition_market,
    per_market_submission_limit,
    stable_idempotency_key,
    submission_outcome,
    unwrap_response,
)
from source_scorer import SourceScorer
from miner import (
    DDGSException,
    GroqError,
    analyze_evidence,
    build_evidence_pack,
    build_fact_note,
    build_search_query,
    collect_evidence,
    groq_api_key,
    host_from_url,
    note_has_date,
    verify_quote,
)


MIN_ODDS = 0.20
MAX_ODDS = 0.80
PRIZE_MIN_SUBMISSIONS = 10
PRIZE_MIN_MARKETS = 3
STANCE_ORDER = {"supporting": 0, "contradicting": 1, "context": 2}


def market_odds(market):
    value = market.get("yes_odds")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    odds = market.get("odds")
    if isinstance(odds, dict):
        value = odds.get("yes")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


DEFAULT_WATCH_MINUTES = 30.0
DEFAULT_WAIT_SECONDS = 60
POT_BASE_UNITS = 1_000_000
TERMINAL_STATUSES = {"judged", "rejected", "failed", "unmatched"}
EXIT_DAILY_CAP = 3
RECEIPT_LOG_PATH = Path(__file__).with_name("receipts.jsonl")


def market_pot(market):
    """Return the remaining judgement pot in USDC base units, if reported."""
    pots = market.get("potsRemaining") or market.get("pots")
    if not isinstance(pots, dict):
        return None
    value = pots.get("judgement")
    if isinstance(value, bool):
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def market_context(market):
    """Return the fields that tell the model what the market actually needs."""
    context = {
        "resolution_criteria": market.get("resolutionCriteria"),
        "data_sources": market.get("dataSources"),
        "listed_at": market.get("listedAt"),
        "evidence_cutoff_at": market.get("evidenceCutoffAt"),
        "closes_at": market.get("closesAt"),
        "yes_odds": market_odds(market),
    }
    return {key: value for key, value in context.items() if value not in (None, "")}


def research_queries(market):
    """Build a keyword query plus up to two source-domain queries."""
    question = str(market.get("question") or "").strip()
    if not question:
        return []
    query = build_search_query(question)
    hosts = []
    for source in market.get("dataSources") or []:
        if not isinstance(source, str):
            continue
        host = host_from_url(source) if "://" in source else source.strip().casefold()
        host = host.removeprefix("www.")
        if host and host not in hosts:
            hosts.append(host)
    return [query] + [
        build_search_query(f"{query} site:{host}") for host in hosts[:2]
    ]


def merge_evidence(*batches):
    """Merge search batches, remove duplicate URLs, and renumber source IDs."""
    merged = []
    seen_urls = set()
    for batch in batches:
        for item in batch or []:
            url = str(item.get("url") or "").strip().rstrip("/").casefold()
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            merged.append({**item, "id": f"S{len(merged) + 1}"})
    return merged


def verify_candidates(candidates, allow_unverified=False, fetcher=None):
    """Keep only candidates whose quote is present on the live page.

    With allow_unverified, an unfetchable source is kept because the note
    still repeats the exact text; a page that loaded without the quote is
    never submitted, since the judge would reject it as unverifiable.
    """
    kept = []
    rejected = []
    for candidate in candidates:
        quote = str((candidate.get("item") or {}).get("evidence_quote") or "")
        result = verify_quote(candidate["links"][0], quote, fetcher=fetcher)
        candidate["verification"] = result
        if result["status"] == "verified" or (
            allow_unverified and result["status"] == "unfetchable"
        ):
            kept.append(candidate)
        else:
            rejected.append((candidate, result))
    return kept, rejected


def wait_for_receipt(client, submission_id, timeout=DEFAULT_WAIT_SECONDS, sleep=time.sleep):
    """Poll one submission until it is judged, or until the timeout expires."""
    deadline = time.monotonic() + max(0, timeout)
    response = {}
    while True:
        response = unwrap_response(client.get_submission(submission_id)) or {}
        status = str(response.get("status") or "").lower()
        if status in TERMINAL_STATUSES or time.monotonic() >= deadline:
            return response
        sleep(5)


def receipt_lines(receipt):
    """Return human-readable verdict, reward, and zero-pay details."""
    lines = []
    for line in receipt.get("markets") or []:
        if not isinstance(line, dict):
            continue
        parts = [
            str(line.get("verdict") or line.get("status") or "pending"),
        ]
        reason = str(line.get("reason") or "").strip()
        if reason:
            parts.append(reason)
        bounty = line.get("bounty") or {}
        if isinstance(bounty, dict) and bounty.get("amount"):
            parts.append(
                f"bounty {bounty.get('amount')} ({bounty.get('state') or 'held'})"
            )
        if line.get("settlementUpTo"):
            parts.append(f"settlement up to {line['settlementUpTo']}")
        if line.get("zeroPayReason"):
            parts.append(f"zero-pay: {line['zeroPayReason']}")
        lines.append(" | ".join(parts))
    return lines


def evidence_fingerprint(market_id, quote):
    """Return a stable hash of the market plus the exact quoted fact."""
    compact = "".join(
        character for character in str(quote or "").casefold() if character.isalnum()
    )
    if not compact:
        return ""
    payload = f"{str(market_id).casefold()}|{compact}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def daily_cap_reached(receipt):
    """True when a judged receipt reports that the daily reward cap was hit."""
    for line in receipt.get("markets") or []:
        if isinstance(line, dict) and line.get("zeroPayReason") == "daily_cap":
            return True
    return receipt.get("zeroPayReason") == "daily_cap"


def append_receipt_log(entry, receipt, path=None):
    """Append one compact judged-receipt record to the local JSONL dataset."""
    target = Path(path or os.getenv("DELPHI_RECEIPT_LOG") or RECEIPT_LOG_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    markets = []
    for line in receipt.get("markets") or []:
        if not isinstance(line, dict):
            continue
        bounty = line.get("bounty")
        if not isinstance(bounty, dict):
            bounty = {}
        markets.append({
            "verdict": line.get("verdict") or line.get("status") or "pending",
            "reason": line.get("reason") or "",
            "bounty": bounty.get("amount") or "",
            "bounty_state": bounty.get("state") or "",
            "settlement_up_to": line.get("settlementUpTo") or "",
            "zero_pay_reason": line.get("zeroPayReason") or "",
        })
    record = {
        "logged_at": datetime.now(timezone.utc).isoformat(),
        "submission_id": entry.get("id") or "",
        "market": entry.get("market") or "",
        "source": entry.get("source") or "",
        "status": receipt.get("status") or "",
        "markets": markets,
    }
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def select_markets(markets, min_odds=MIN_ODDS, max_odds=MAX_ODDS, min_pot=0):
    """Open evidence markets inside the odds band, largest pot first."""
    selected = []
    for raw_market in markets or []:
        market = normalize_competition_market(raw_market)
        if not market.get("address"):
            continue
        if market.get("evidenceOpen") is False:
            continue
        if market.get("status") not in (None, "open"):
            continue
        odds = market_odds(market)
        if odds is None or not min_odds <= odds <= max_odds:
            continue
        pot = market_pot(market)
        if min_pot and pot is not None and pot < min_pot:
            continue
        selected.append(market)

    def cutoff(market):
        return str(market.get("evidenceCutoffAt") or market.get("closesAt") or "")

    selected.sort(
        key=lambda market: (
            cutoff(market) == "",
            -(market_pot(market) or 0),
            cutoff(market),
        )
    )
    return selected


def prioritize_unused_markets(markets, used_market_ids):
    """Keep pot order but try markets with no local submission first."""
    used = {str(value).casefold() for value in used_market_ids or []}
    unused, used_markets = [], []
    for market in markets or []:
        address = str(market.get("address") or "").casefold()
        (used_markets if address in used else unused).append(market)
    return unused + used_markets


def candidate_submissions(pack, limit, stance=None):
    """Build dated submissions for one stance only."""
    if limit <= 0 or stance == "unknown":
        return []

    items = sorted(
        pack.get("evidence_items") or [],
        key=lambda item: STANCE_ORDER.get(item.get("stance"), 3),
    )
    candidates = []
    for item in items:
        item_stance = item.get("stance")
        if item_stance not in STANCE_ORDER:
            continue
        source = item.get("source") or {}
        url = str(source.get("url") or "").strip()
        if not url:
            continue
        note = build_fact_note(item)
        if not note_has_date(note):
            continue
        candidates.append({"note": note, "links": [url], "item": item})

    if stance is None:
        stance = candidates[0]["item"]["stance"] if candidates else None
    if stance not in STANCE_ORDER:
        return []
    return [
        candidate
        for candidate in candidates
        if candidate["item"]["stance"] == stance
    ][:limit]


def print_progress(client):
    try:
        submissions = client.list_all_submissions()
    except DelphiAPIError as error:
        print(f"Could not read submissions: {error}")
        return
    progress = judged_progress(submissions)
    print(
        f"\nPrize minimum: {progress['judged']}/{PRIZE_MIN_SUBMISSIONS} judged "
        f"submissions across {progress['markets']}/{PRIZE_MIN_MARKETS} markets."
    )
    pending = sum(
        1
        for submission in submissions
        if submission.get("status") in {"queued", "judging"}
    )
    if pending:
        print(f"{pending} submission(s) still queued or judging.")


def run_once(args):
    load_dotenv()
    if not groq_api_key():
        print("Set GROQ_API_KEY in .env before running the agent.", file=sys.stderr)
        return 2
    if not (os.getenv("DELPHI_API_ACCESS_KEY") or os.getenv("DELPHI_API_KEY")):
        print(
            "Set DELPHI_API_ACCESS_KEY in .env before running the agent.",
            file=sys.stderr,
        )
        return 2
    if not (os.getenv("SERPER_API_KEY") or "").strip():
        print(
            "Set SERPER_API_KEY in .env before running the agent; Serper is "
            "the primary search engine.",
            file=sys.stderr,
        )
        return 2

    client = DelphiClient(harness="agent")
    store = SubmissionStore()
    source_scorer = None
    if args.score_sources:
        source_scorer = SourceScorer(
            path=os.getenv("DELPHI_RECEIPT_LOG") or RECEIPT_LOG_PATH,
            min_samples=args.min_source_samples,
        )

    try:
        limits = unwrap_response(client.get_limits()) or {}
        terms = unwrap_response(client.get_terms()) or {}
    except DelphiAPIError as error:
        print(f"Cannot use the evidence API: {error}", file=sys.stderr)
        print(
            "Check https://competition.delphi.fyi/skill.md for the access steps.",
            file=sys.stderr,
        )
        return 2

    if not terms.get("acceptedAt"):
        print("The account has not accepted Delphi's current terms.")
        print(f"  Terms: {terms.get('url') or 'https://delphi.fyi/tos'}")
        print(f"  Version: {terms.get('version') or 'unknown'}")
        print("Read them and accept in app.py, then run this agent again.")
        return 2

    per_market = per_market_submission_limit(limits)
    if per_market <= 0:
        print(
            "This account cannot submit on any market (blocked tier or zero cap). "
            "Check GET /limits on Delphi.",
            file=sys.stderr,
        )
        return 2

    daily_left = limits.get("dailyCapLeft")
    if (
        isinstance(daily_left, int)
        and not isinstance(daily_left, bool)
        and daily_left <= 0
    ):
        print("Daily reward cap reached; no submissions until it resets.")
        return EXIT_DAILY_CAP

    hourly = limits.get("submitsLeftThisHour")
    budget = args.max_submissions
    if isinstance(hourly, int) and not isinstance(hourly, bool):
        budget = min(budget, hourly)
    if budget <= 0:
        print("No submissions left this hour. Try after the hour resets.")
        return 1

    try:
        markets = client.list_markets()
    except (DelphiAPIError, OSError, ValueError) as error:
        print(f"Could not load competition markets: {error}", file=sys.stderr)
        return 2

    wanted = {address.lower() for address in args.market}
    if wanted:
        markets = [
            market
            for market in markets
            if str(market.get("address") or "").lower() in wanted
        ]
    markets = select_markets(
        markets,
        args.min_odds,
        args.max_odds,
        min_pot=int(max(0.0, args.min_pot) * POT_BASE_UNITS),
    )
    used_market_ids = store.submitted_market_ids()
    used = {value.casefold() for value in used_market_ids}
    if args.skip_used_markets:
        markets = [
            market
            for market in markets
            if str(market.get("address") or "").casefold() not in used
        ]
    else:
        markets = prioritize_unused_markets(markets, used_market_ids)
    if not markets:
        if args.skip_used_markets and used_market_ids:
            print(
                "Every eligible market already has a local submission; "
                "wait for new markets or drop --skip-used-markets."
            )
        else:
            print("No open evidence markets inside the odds band. Try again later.")
        return 1

    print(
        f"{len(markets)} eligible market(s); per-market cap {per_market}; "
        f"hourly budget {budget}; mode {'SUBMIT' if args.submit else 'DRY RUN'}."
    )

    submitted = 0
    used_markets = set()
    receipts = []
    daily_cap = False
    for market in markets:
        if submitted >= budget or len(used_markets) >= args.max_markets:
            break
        address = market["address"]
        question = str(market.get("question") or address)
        print(f"[{address}] {question}")
        locked_stance = store.stance_for_market(address)
        if locked_stance == "unknown":
            print(
                "  skipped: prior submissions have no consistent recorded "
                "stance; refusing to risk submitting both sides"
            )
            continue

        try:
            entry = unwrap_response(client.get_entry_state(address)) or {}
        except DelphiAPIError as error:
            print(f"  skipped: entry state unavailable ({error})")
            continue
        if not entry.get("canSubmit", False):
            print(f"  skipped: {entry.get('reason') or 'not accepting evidence'}")
            continue

        entry_limit = (entry.get("standing") or {}).get("submissionsPerMarket")
        if isinstance(entry_limit, int) and not isinstance(entry_limit, bool):
            market_cap = min(per_market, entry_limit)
        else:
            market_cap = per_market
        remaining = entry.get("remainingOnMarket")
        if isinstance(remaining, int) and not isinstance(remaining, bool):
            market_cap = min(market_cap, remaining)
        market_cap = min(market_cap, budget - submitted)
        if market_cap <= 0:
            print("  skipped: no submissions left on this market")
            continue

        print(f"  {market_cap} slot(s) available; researching...")
        try:
            queries = research_queries(market)
            evidence = merge_evidence(
                *(collect_evidence(query, args.results) for query in queries)
            )
            if not evidence:
                raise ValueError("no usable search results")
            if source_scorer is not None:
                before = len(evidence)
                evidence = source_scorer.rank(evidence)
                if len(evidence) < before:
                    print(
                        f"  source scorer filtered {before - len(evidence)} "
                        "weak result(s)"
                    )
                if not evidence:
                    raise ValueError("no usable sources after scoring")
            analysis = analyze_evidence(
                question,
                evidence,
                context=market_context(market),
            )
            pack = build_evidence_pack(question, evidence, analysis)
        except (DDGSException, GroqError, OSError, RuntimeError, ValueError) as error:
            print(f"  skipped: research failed ({error})")
            continue

        candidates = candidate_submissions(pack, market_cap, locked_stance)
        if args.verify and candidates:
            candidates, rejected = verify_candidates(
                candidates,
                allow_unverified=args.allow_unverified,
            )
            for candidate, result in rejected:
                print(
                    f"  dropped {result['status']} source: "
                    f"{candidate['links'][0]} ({result['reason']})"
                )
        if not candidates:
            print("  skipped: no dated, sourced fact passed verification")
            continue

        market_stance = candidates[0]["item"]["stance"]
        if args.submit:
            locked_stance = store.lock_market_stance(address, market_stance)
            if locked_stance != market_stance:
                print(
                    f"  skipped: market stance is locked to {locked_stance}; "
                    f"refusing {market_stance} evidence"
                )
                continue
            print(f"  market stance locked to {market_stance}")
        else:
            print(f"  dry-run stance selection: {market_stance}")

        for candidate in candidates:
            if submitted >= budget:
                break
            note = candidate["note"]
            quote = str(
                (candidate.get("item") or {}).get("evidence_quote") or ""
            )
            candidate_key = evidence_fingerprint(address, quote)
            if candidate_key and store.has_evidence(address, candidate_key):
                print("  skipped a previously submitted fact")
                continue
            if store.has_duplicate(address, note):
                print("  skipped a local duplicate")
                continue
            if not args.submit:
                print(
                    f"  would submit ({len(note)} chars, "
                    f"{len(candidate['links'])} link):"
                )
                print("    " + note.replace("\n", "\n    "))
                submitted += 1
                used_markets.add(address)
                continue

            key = stable_idempotency_key(address, note)
            try:
                response = client.submit_evidence(
                    address,
                    note,
                    candidate["links"],
                    idempotency_key=key,
                )
            except (DelphiAPIError, OSError) as error:
                print(f"  submission failed: {error}")
                if "429" in str(error) or "rate" in str(error).lower():
                    print_progress(client)
                    return 1
                break

            outcome = submission_outcome(response)
            store.record(
                address,
                note,
                candidate["links"],
                response,
                key,
                counts_toward_limit=outcome["countsTowardLimit"],
                evidence_key=candidate_key,
                stance=candidate["item"]["stance"],
            )
            if outcome["countsTowardLimit"]:
                submitted += 1
                used_markets.add(address)
            receipt = outcome["submission"].get("id") or ""
            if receipt:
                receipts.append({
                    "id": receipt,
                    "key": key,
                    "market": address,
                    "source": candidate["links"][0],
                })
            if daily_cap_reached(outcome["submission"]):
                daily_cap = True
                print("  daily reward cap reached; stopping research")
                break
            detail = outcome["code"] or outcome["message"]
            print(
                f"  {outcome['status']} {receipt}".rstrip()
                + (f" ({detail})" if detail else "")
            )

            try:
                limits = unwrap_response(client.get_limits()) or {}
                left = limits.get("submitsLeftThisHour")
                if isinstance(left, int) and not isinstance(left, bool):
                    budget = min(args.max_submissions, left)
                if isinstance(left, int) and left <= 0:
                    print("  hourly submission limit reached")
                    break
            except DelphiAPIError:
                pass

    if args.wait_seconds > 0 and receipts:
        deadline = time.monotonic() + args.wait_seconds
        for entry in receipts:
            receipt_id = entry["id"]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print("  Receipt wait budget exhausted; check the dashboard later.")
                break
            try:
                judged = wait_for_receipt(client, receipt_id, timeout=remaining)
            except DelphiAPIError as error:
                print(f"  receipt {receipt_id} unavailable: {error}")
                continue
            store.update_response(entry["key"], judged)
            try:
                append_receipt_log(entry, judged)
            except OSError as error:
                print(f"  could not write the receipt log: {error}")
            for line in receipt_lines(judged):
                print(f"  receipt {receipt_id}: {line}")
            if daily_cap_reached(judged):
                daily_cap = True
            if judged.get("status") in TERMINAL_STATUSES:
                print(f"  receipt {receipt_id}: final {judged.get('status')}")

    if args.submit:
        print_progress(client)
    else:
        print(
            f"Dry run: {submitted} submission(s) planned across "
            f"{len(used_markets)} market(s). Re-run without --dry-run to send."
        )
    if daily_cap:
        print("Daily reward cap reached; stopping so quota is not wasted.")
        return EXIT_DAILY_CAP
    return 0


def watch(args, run_once_fn=run_once, sleep_fn=time.sleep):
    """Run repeatedly, stopping on configuration, terms, or daily-cap exhaustion."""
    cycle = 0
    while True:
        cycle += 1
        code = run_once_fn(args)
        if code in (2, EXIT_DAILY_CAP):
            return code
        if args.max_cycles and cycle >= args.max_cycles:
            return 0
        delay = max(1.0, args.interval_minutes * 60)
        print(
            f"\nWatch cycle {cycle} complete; next run in "
            f"{args.interval_minutes:g} minute(s)."
        )
        try:
            sleep_fn(delay)
        except KeyboardInterrupt:
            print("\nStopped watch mode.")
            return 0


def run(args):
    if args.watch:
        return watch(args)
    return run_once(args)


def _configure_console():
    """Keep Windows cp1252 terminals from crashing on Unicode evidence text."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main(argv=None):
    _configure_console()
    parser = argparse.ArgumentParser(
        description="Run the Delphi evidence agent without a human in the loop."
    )
    parser.add_argument(
        "--dry-run",
        dest="submit",
        action="store_false",
        help="Research and print the plan without sending anything.",
    )
    parser.add_argument(
        "--submit",
        dest="submit",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(submit=True)
    parser.add_argument(
        "--max-submissions",
        type=int,
        default=PRIZE_MIN_SUBMISSIONS,
        help="Stop after this many slots (default: the 10 needed for prizes).",
    )
    parser.add_argument(
        "--max-markets",
        type=int,
        default=5,
        help="Stop after this many distinct markets (default: 5).",
    )
    parser.add_argument(
        "--skip-used-markets",
        action="store_true",
        help="Skip any market with a prior local submission instead of trying "
        "unused markets first.",
    )
    parser.add_argument(
        "--market",
        action="append",
        default=[],
        help="Only use this market address; repeat for several markets.",
    )
    parser.add_argument(
        "--results",
        type=int,
        default=5,
        help="Search results per query, 1 to 10 (default: 5).",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Keep researching on an interval instead of running once.",
    )
    parser.add_argument(
        "--interval-minutes",
        type=float,
        default=DEFAULT_WATCH_MINUTES,
        help=f"Minutes between watch cycles (default: {DEFAULT_WATCH_MINUTES:g}).",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=0,
        help="Stop after this many watch cycles; 0 runs until stopped.",
    )
    parser.add_argument(
        "--min-pot",
        type=float,
        default=1.0,
        help="Skip markets whose remaining judgement pot is below this USDC value.",
    )
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=DEFAULT_WAIT_SECONDS,
        help="Total seconds to poll receipts after a batch; 0 disables polling.",
    )
    parser.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="Skip live-page quote verification (not recommended).",
    )
    parser.add_argument(
        "--no-source-scoring",
        dest="score_sources",
        action="store_false",
        help="Ignore receipt history when ranking search results.",
    )
    parser.add_argument(
        "--min-source-samples",
        type=int,
        default=3,
        help="Judgments needed before a weak domain is dropped (default: 3).",
    )
    parser.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Allow a source that cannot be fetched if its note repeats the quote.",
    )
    parser.add_argument("--min-odds", type=float, default=MIN_ODDS)
    parser.add_argument("--max-odds", type=float, default=MAX_ODDS)
    args = parser.parse_args(argv)

    if args.max_submissions < 1:
        parser.error("--max-submissions must be at least 1")
    if args.interval_minutes <= 0:
        parser.error("--interval-minutes must be greater than 0")
    if args.max_cycles < 0:
        parser.error("--max-cycles cannot be negative")
    if args.min_pot < 0:
        parser.error("--min-pot cannot be negative")
    if args.wait_seconds < 0:
        parser.error("--wait-seconds cannot be negative")
    if args.min_source_samples < 1:
        parser.error("--min-source-samples must be at least 1")
    if args.max_markets < 1:
        parser.error("--max-markets must be at least 1")
    if not 1 <= args.results <= 10:
        parser.error("--results must be between 1 and 10")
    if not 0 <= args.min_odds < args.max_odds <= 1:
        parser.error("--min-odds must be below --max-odds, both within 0 and 1")

    return run(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        raise SystemExit(130)
