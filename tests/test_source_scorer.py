import json
import tempfile
import unittest
from pathlib import Path

from source_scorer import SourceScorer, source_host


def receipt(submission_id, source, verdict, bounty="", zero_pay=""):
    return {
        "submission_id": submission_id,
        "source": source,
        "status": "judged",
        "markets": [{
            "verdict": verdict,
            "reason": "",
            "bounty": bounty,
            "bounty_state": "held" if bounty else "",
            "settlement_up_to": "",
            "zero_pay_reason": zero_pay,
        }],
    }


class SourceScorerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="delphi-sources-")
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "receipts.jsonl"

    def write(self, records):
        with self.path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")

    def test_normalizes_www_and_subdomains(self):
        self.assertEqual(source_host("https://www.reuters.com/world"), "reuters.com")
        self.assertEqual(source_host("https://data.bls.gov/timeseries"), "data.bls.gov")
        self.assertEqual(source_host("not a url"), "")

    def test_scores_bounties_above_rejections(self):
        self.write([
            receipt("1", "https://www.reuters.com/a", "accepted", "5000000"),
            receipt("2", "https://www.reuters.com/b", "accepted", "2500000"),
            receipt("3", "https://randomblog.net/a", "rejected", zero_pay="unverifiable"),
            receipt("4", "https://randomblog.net/b", "rejected", zero_pay="below_minimum"),
        ])
        scorer = SourceScorer(self.path, min_samples=2)
        self.assertGreater(scorer.score_for("https://www.reuters.com/c"), 0)
        self.assertLess(scorer.score_for("https://randomblog.net/c"), 0)
        self.assertEqual(scorer.stats["reuters.com"].judgments, 2)
        self.assertEqual(scorer.stats["reuters.com"].bounties, 2)

    def test_accepted_but_zero_pay_ranks_below_a_bounty(self):
        self.write([
            receipt("1", "https://weak.example/a", "accepted", zero_pay="below_minimum"),
            receipt("2", "https://paid.example/a", "accepted", "5000000"),
        ])
        scorer = SourceScorer(self.path)
        self.assertLess(
            scorer.score_for("https://weak.example/a"),
            scorer.score_for("https://paid.example/a"),
        )

    def test_drops_a_consistently_weak_domain(self):
        self.write([
            receipt("1", "https://www.reuters.com/a", "accepted", "5000000"),
            receipt("2", "https://randomblog.net/a", "rejected", zero_pay="unverifiable"),
            receipt("3", "https://randomblog.net/b", "rejected", zero_pay="below_minimum"),
        ])
        scorer = SourceScorer(self.path, min_samples=2, keep_minimum=2)
        evidence = [
            {"url": "https://randomblog.net/a"},
            {"url": "https://unknown.gov/x"},
            {"url": "https://www.reuters.com/a"},
            {"url": "https://another.org/y"},
        ]
        ranked = scorer.rank(evidence)
        self.assertEqual(ranked[0]["url"], "https://www.reuters.com/a")
        self.assertNotIn(
            "https://randomblog.net/a",
            [item["url"] for item in ranked],
        )

    def test_keeps_neutral_domains_without_history(self):
        scorer = SourceScorer(self.path)
        self.assertEqual(scorer.score_for("https://unknown.gov/a"), 0.0)
        evidence = [{"url": "https://unknown.gov/a"}]
        self.assertEqual(scorer.rank(evidence), evidence)

    def test_latest_record_wins_and_malformed_lines_are_ignored(self):
        self.write([
            receipt("same", "https://www.reuters.com/a", "rejected"),
            receipt("same", "https://www.reuters.com/a", "accepted", "1000000"),
        ])
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write("not json\n")
        scorer = SourceScorer(self.path, min_samples=1)
        stats = scorer.stats["reuters.com"]
        self.assertEqual(stats.judgments, 1)
        self.assertEqual(stats.accepted, 1)


if __name__ == "__main__":
    unittest.main()
