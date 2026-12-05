import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import agent
from agent import (
    EXIT_DAILY_CAP,
    append_receipt_log,
    candidate_submissions,
    daily_cap_reached,
    evidence_fingerprint,
    market_odds,
    merge_evidence,
    prioritize_unused_markets,
    receipt_lines,
    research_queries,
    select_markets,
    verify_candidates,
    wait_for_receipt,
    watch,
)


def make_market(
    address,
    odds=0.5,
    evidence_open=True,
    status="open",
    cutoff="2026-12-02T00:00:00Z",
):
    return {
        "address": address,
        "question": "Will the sample market resolve?",
        "odds": {"yes": odds, "no": 1 - odds},
        "evidenceOpen": evidence_open,
        "status": status,
        "evidenceCutoffAt": cutoff,
    }


class SelectMarketsTests(unittest.TestCase):
    def test_keeps_only_open_markets_inside_the_odds_band(self):
        markets = [
            make_market("0x" + "1" * 40, odds=0.50),
            make_market("0x" + "2" * 40, odds=0.95),
            make_market("0x" + "3" * 40, odds=0.05),
            make_market("0x" + "4" * 40, odds=0.50, evidence_open=False),
            make_market("0x" + "5" * 40, odds=0.50, status="closed"),
        ]
        selected = select_markets(markets)
        self.assertEqual([market["address"] for market in selected], ["0x" + "1" * 40])

    def test_sorts_by_evidence_cutoff(self):
        later = make_market("0x" + "a" * 40, cutoff="2026-12-05T00:00:00Z")
        sooner = make_market("0x" + "b" * 40, cutoff="2026-12-01T00:00:00Z")
        selected = select_markets([later, sooner])
        self.assertEqual(selected[0]["address"], sooner["address"])

    def test_market_odds_reads_raw_and_normalized_shapes(self):
        self.assertEqual(market_odds({"odds": {"yes": 0.42}}), 0.42)
        self.assertEqual(market_odds({"yes_odds": 0.37}), 0.37)
        self.assertIsNone(market_odds({}))

    def test_select_markets_keeps_an_already_normalized_yes_odds(self):
        selected = select_markets([{
            "address": "0x" + "c" * 40,
            "yes_odds": 0.55,
            "status": "open",
            "evidenceOpen": True,
        }])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["yes_odds"], 0.55)


class CandidateSubmissionTests(unittest.TestCase):
    def pack(self):
        return {
            "evidence_items": [
                {
                    "stance": "contradicting",
                    "finding": "A later report revised the figure.",
                    "evidence_quote": "The revised figure was 1.9 percent.",
                    "source": {
                        "title": "Later report",
                        "url": "https://example.org/later",
                        "date": "2026-12-02",
                    },
                },
                {
                    "stance": "supporting",
                    "finding": "The bureau reported 2.1 percent.",
                    "evidence_quote": "Annual inflation was 2.1 percent.",
                    "source": {
                        "title": "Bureau release",
                        "url": "https://stats.example/release",
                        "date": "2026-12-01",
                    },
                },
                {
                    "stance": "supporting",
                    "finding": "No publication date is available.",
                    "evidence_quote": "A quote with no date.",
                    "source": {
                        "title": "Undated page",
                        "url": "https://example.org/undated",
                        "date": None,
                    },
                },
            ]
        }

    def test_candidates_use_one_stance_per_market(self):
        candidates = candidate_submissions(self.pack(), 3)
        self.assertEqual(len(candidates), 1)
        self.assertIn("stats.example", candidates[0]["links"][0])
        self.assertIn('Exact source text: "Annual inflation was 2.1 percent."', candidates[0]["note"])
        self.assertEqual(candidates[0]["item"]["stance"], "supporting")

    def test_candidates_follow_an_existing_market_stance(self):
        candidates = candidate_submissions(
            self.pack(),
            3,
            stance="contradicting",
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["links"], ["https://example.org/later"])

    def test_unknown_market_stance_blocks_candidate_submissions(self):
        self.assertEqual(
            candidate_submissions(self.pack(), 3, stance="unknown"),
            [],
        )

    def test_respects_the_slot_limit(self):
        self.assertEqual(len(candidate_submissions(self.pack(), 1)), 1)
        self.assertEqual(candidate_submissions(self.pack(), 0), [])

    def test_skips_items_without_a_date(self):
        pack = {"evidence_items": [self.pack()["evidence_items"][2]]}
        self.assertEqual(candidate_submissions(pack, 3), [])


class PotAndQueryTests(unittest.TestCase):
    def test_unused_markets_are_tried_before_previously_submitted_ones(self):
        first = make_market("0xaaa", odds=0.4)
        second = make_market("0xbbb", odds=0.4)
        third = make_market("0xccc", odds=0.4)
        ordered = prioritize_unused_markets(
            [first, second, third],
            {"0xbbb"},
        )
        self.assertEqual(
            [market["address"] for market in ordered],
            ["0xaaa", "0xccc", "0xbbb"],
        )

    def test_skips_markets_below_the_minimum_pot(self):
        small = make_market("0x" + "1" * 40)
        small["potsRemaining"] = {"judgement": "1000000"}
        large = make_market("0x" + "2" * 40)
        large["potsRemaining"] = {"judgement": "9000000"}
        selected = select_markets([small, large], min_pot=2000000)
        self.assertEqual([market["address"] for market in selected], [large["address"]])

    def test_ranks_a_larger_pot_above_a_sooner_cutoff(self):
        early_small = make_market("0x" + "a" * 40, cutoff="2026-12-01T00:00:00Z")
        early_small["potsRemaining"] = {"judgement": "1000000"}
        later_large = make_market("0x" + "b" * 40, cutoff="2026-12-05T00:00:00Z")
        later_large["potsRemaining"] = {"judgement": "9000000"}
        selected = select_markets([early_small, later_large])
        self.assertEqual(selected[0]["address"], later_large["address"])

    def test_research_queries_target_listed_data_sources(self):
        market = make_market("0x" + "c" * 40)
        market["dataSources"] = [
            "https://www.yna.co.kr",
            "https://koreajoongangdaily.joins.com/news",
            "https://yna.co.kr/duplicate",
        ]
        queries = research_queries(market)
        self.assertEqual(queries[0], "sample market resolve")
        self.assertIn("sample market resolve site:yna.co.kr", queries)
        self.assertIn(
            "sample market resolve site:koreajoongangdaily.joins.com",
            queries,
        )
        self.assertEqual(len(queries), 3)


class EvidenceMergeTests(unittest.TestCase):
    def test_dedupes_urls_and_renumbers_source_ids(self):
        first = [
            {"id": "S1", "url": "https://example.org/a"},
            {"id": "S2", "url": "https://example.org/b"},
        ]
        second = [
            {"id": "S1", "url": "https://example.org/a/"},
            {"id": "S3", "url": "https://example.org/c"},
        ]
        merged = merge_evidence(first, second)
        self.assertEqual([item["id"] for item in merged], ["S1", "S2", "S3"])
        self.assertEqual([item["url"] for item in merged], [
            "https://example.org/a",
            "https://example.org/b",
            "https://example.org/c",
        ])


class QuoteVerificationTests(unittest.TestCase):
    def candidate(self, quote, url="https://example.org/release"):
        return {
            "links": [url],
            "item": {"evidence_quote": quote},
        }

    def test_keeps_only_quotes_present_on_the_live_page(self):
        page = "Headline. Annual inflation was 2.1 percent in November."
        verified = self.candidate("Annual inflation was 2.1 percent.")
        missing = self.candidate("Annual inflation was 9.9 percent.")
        kept, rejected = verify_candidates(
            [verified, missing],
            fetcher=lambda url: page,
        )
        self.assertEqual(kept, [verified])
        self.assertEqual(rejected[0][1]["status"], "not_found")

    def test_allow_unverified_keeps_an_unfetchable_source(self):
        candidate = self.candidate("A quoted fact.")

        def blocked(url):
            raise OSError("blocked")

        kept, rejected = verify_candidates(
            [candidate],
            allow_unverified=True,
            fetcher=blocked,
        )
        self.assertEqual(kept, [candidate])
        self.assertEqual(rejected, [])


class ReceiptTests(unittest.TestCase):
    def test_returns_terminal_receipt_and_formats_bounty(self):
        class Client:
            def get_submission(self, submission_id):
                return {
                    "status": "judged",
                    "markets": [{
                        "verdict": "accepted",
                        "reason": "moved the forecast",
                        "bounty": {"amount": "5000000", "state": "held"},
                        "settlementUpTo": "7000000",
                    }],
                }

        receipt = wait_for_receipt(Client(), "sub-1", timeout=0)
        lines = receipt_lines(receipt)
        self.assertEqual(receipt["status"], "judged")
        self.assertEqual(len(lines), 1)
        self.assertIn("accepted", lines[0])
        self.assertIn("bounty 5000000 (held)", lines[0])
        self.assertIn("settlement up to 7000000", lines[0])


class PersistentFactTests(unittest.TestCase):
    def test_fingerprint_ignores_case_and_punctuation(self):
        first = evidence_fingerprint(
            "0xabc",
            "Inflation was 2.1 percent in November.",
        )
        second = evidence_fingerprint(
            "0xABC",
            "inflation was 2.1 percent in November",
        )
        self.assertEqual(first, second)
        self.assertNotEqual(
            first,
            evidence_fingerprint("0xdef", "Inflation was 2.1 percent in November."),
        )

    def test_daily_cap_reason_is_detected_in_market_lines(self):
        receipt = {
            "status": "judged",
            "markets": [{
                "verdict": "accepted",
                "zeroPayReason": "daily_cap",
            }],
        }
        self.assertTrue(daily_cap_reached(receipt))
        self.assertFalse(daily_cap_reached({
            "status": "judged",
            "markets": [{"verdict": "accepted", "zeroPayReason": "below_minimum"}],
        }))

    def test_receipt_log_appends_compact_jsonl_records(self):
        entry = {
            "id": "sub-1",
            "market": "0xabc",
            "source": "https://example.org/report",
        }
        receipt = {
            "status": "judged",
            "markets": [{
                "verdict": "accepted",
                "reason": "useful",
                "bounty": {"amount": "5000000", "state": "held"},
                "settlementUpTo": "7000000",
                "zeroPayReason": "",
            }],
        }
        with tempfile.TemporaryDirectory(prefix="delphi-receipts-") as directory:
            path = Path(directory) / "receipts.jsonl"
            append_receipt_log(entry, receipt, path=path)
            append_receipt_log(entry, receipt, path=path)
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["submission_id"], "sub-1")
        self.assertEqual(rows[0]["market"], "0xabc")
        self.assertEqual(rows[0]["markets"][0]["bounty"], "5000000")
        self.assertEqual(rows[0]["markets"][0]["settlement_up_to"], "7000000")


class AutoSubmitDefaultTests(unittest.TestCase):
    def test_plain_invocation_submits_without_a_flag(self):
        with patch("agent.run_once", return_value=0) as run_once:
            self.assertEqual(agent.main([]), 0)
        args = run_once.call_args.args[0]
        self.assertTrue(args.submit)
        self.assertEqual(args.max_submissions, 10)

    def test_dry_run_disables_submission(self):
        with patch("agent.run_once", return_value=0) as run_once:
            self.assertEqual(agent.main(["--dry-run"]), 0)
        self.assertFalse(run_once.call_args.args[0].submit)


class WatchTests(unittest.TestCase):
    def args(self, cycles=2):
        class Args:
            max_cycles = cycles
            interval_minutes = 0.01

        return Args()

    def test_runs_the_requested_number_of_cycles(self):
        calls = []
        code = watch(
            self.args(2),
            run_once_fn=lambda args: calls.append(1) or 0,
            sleep_fn=lambda seconds: None,
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 2)

    def test_stops_on_a_configuration_error(self):
        calls = []
        code = watch(
            self.args(5),
            run_once_fn=lambda args: calls.append(1) or 2,
            sleep_fn=lambda seconds: None,
        )
        self.assertEqual(code, 2)
        self.assertEqual(len(calls), 1)

    def test_stops_when_the_daily_cap_is_reached(self):
        calls = []
        code = watch(
            self.args(5),
            run_once_fn=lambda args: calls.append(1) or EXIT_DAILY_CAP,
            sleep_fn=lambda seconds: None,
        )
        self.assertEqual(code, EXIT_DAILY_CAP)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
