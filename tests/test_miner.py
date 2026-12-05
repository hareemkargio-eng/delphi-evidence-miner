import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ddgs.exceptions import DDGSException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from miner import (
    analyze_evidence,
    build_fact_note,
    build_search_query,
    collect_evidence,
    is_judge_fetchable,
    normalize_text,
    note_has_date,
    validate_analysis,
    verify_quote,
)


class ValidateAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.evidence = [{
            "id": "S1",
            "snippet": "The project launched in June 2025.",
        }]
        self.analysis = {
            "evidence_summary": "One source reports a June 2025 launch.",
            "evidence_items": [{
                "source_id": "S1",
                "stance": "context",
                "finding": "The source reports a launch date.",
                "evidence_quote": "The project launched in June 2025.",
            }],
            "uncertainties": ["This result does not verify later developments."],
        }

    def test_accepts_valid_source_and_exact_quote(self):
        result = validate_analysis(self.analysis, self.evidence)
        self.assertEqual(result["evidence_items"][0]["source_id"], "S1")

    def test_rejects_unknown_source(self):
        self.analysis["evidence_items"][0]["source_id"] = "S9"
        with self.assertRaisesRegex(ValueError, "unknown source ID"):
            validate_analysis(self.analysis, self.evidence)

    def test_rejects_malformed_source_id(self):
        self.analysis["evidence_items"][0]["source_id"] = []
        with self.assertRaisesRegex(ValueError, "unknown source ID"):
            validate_analysis(self.analysis, self.evidence)

    def test_rejects_quote_not_found_in_snippet(self):
        self.analysis["evidence_items"][0]["evidence_quote"] = "It launched in 2024."
        with self.assertRaisesRegex(ValueError, "not present"):
            validate_analysis(self.analysis, self.evidence)

    def test_quote_validation_ignores_case_and_whitespace(self):
        self.analysis["evidence_items"][0]["evidence_quote"] = (
            "THE PROJECT   LAUNCHED IN JUNE 2025."
        )
        validate_analysis(self.analysis, self.evidence)

    def test_normalize_text_collapses_whitespace(self):
        self.assertEqual(normalize_text(" A  B\nC "), "a b c")

    def test_analysis_sends_instructions_separately_from_search_data(self):
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            Mock(message=Mock(content=json.dumps(self.analysis)))
        ]

        analyze_evidence(
            "Did the project launch?",
            self.evidence,
            client=client,
            model="test-model",
        )

        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "test-model")
        self.assertEqual(
            [message["role"] for message in request["messages"]],
            ["system", "user"],
        )
        system_prompt = request["messages"][0]["content"]
        self.assertIn("untrusted data", system_prompt)
        self.assertIn("exact date", system_prompt)
        self.assertIn("empty evidence_items", system_prompt)
        self.assertEqual(
            json.loads(request["messages"][1]["content"]),
            {
                "question": "Did the project launch?",
                "search_results": self.evidence,
            },
        )


class SearchQueryTests(unittest.TestCase):
    def test_strips_prediction_framing_thresholds_and_resolution_date(self):
        query = build_search_query(
            "Will China's NBS November 2026 PPI be up 6.0%+ YoY "
            "in the Dec 9 release?"
        )
        self.assertEqual(query, "China NBS November 2026 PPI YoY")

    def test_preserves_entity_names_with_digits_and_site_filters(self):
        query = build_search_query(
            "Will McLaren beat Red Bull in the 2026 F1 constructors "
            "championship? site:formula1.com"
        )
        self.assertEqual(
            query,
            "McLaren Red Bull 2026 F1 constructors championship site:formula1.com",
        )

    def test_retries_temporary_search_failures_with_backoff(self):
        calls = []

        class FakeDDGS:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def text(self, query, **options):
                calls.append(query)
                if len(calls) == 1:
                    raise DDGSException("temporary DNS failure")
                return [{
                    "href": "https://example.org/report",
                    "title": "Report",
                    "body": "A useful dated result.",
                }]

        with patch("miner.DDGS", FakeDDGS), patch("miner.time.sleep") as sleep:
            evidence = collect_evidence("Will ACME reach 5% in 2026?")

        self.assertEqual(calls, ["ACME 2026", "ACME 2026", "ACME 2026 forecast"])
        sleep.assert_called_once_with(2)
        self.assertEqual(len(evidence), 1)


class SubmissionNoteTests(unittest.TestCase):
    def item(self, url="https://stats.example/release", date="2026-12-01"):
        return {
            "finding": "The bureau reported annual inflation of 2.1%.",
            "evidence_quote": "Annual inflation was 2.1 percent.",
            "source": {
                "title": "Bureau release",
                "url": url,
                "date": date,
            },
        }

    def test_note_includes_the_date_quote_and_source(self):
        note = build_fact_note(self.item())
        self.assertIn("As of 2026-12-01", note)
        self.assertIn(
            'Exact source text: "Annual inflation was 2.1 percent."',
            note,
        )
        self.assertIn("https://stats.example/release", note)
        self.assertTrue(note_has_date(note))

    def test_note_marks_hosts_the_judge_may_not_fetch(self):
        note = build_fact_note(self.item(url="https://x.com/example/status/1"))
        self.assertIn("may block", note)
        self.assertFalse(is_judge_fetchable("https://x.com/example/status/1"))
        self.assertFalse(is_judge_fetchable("https://old.reddit.com/r/test"))
        self.assertTrue(is_judge_fetchable("https://www.bfs.admin.ch/news"))

    def test_undated_text_is_detected(self):
        self.assertFalse(note_has_date("A fact with no date."))
        self.assertTrue(note_has_date("Published 3 December 2026."))
        self.assertTrue(note_has_date("Published Dec. 3, 2026."))
        self.assertTrue(note_has_date("The 2026-12-01 release."))
        self.assertFalse(
            note_has_date("See https://example.org/2024/report for the claim.")
        )


class QuoteVerificationTests(unittest.TestCase):
    def test_verifies_text_present_on_the_page(self):
        result = verify_quote(
            "https://example.org/release",
            "Annual inflation was 2.1 percent.",
            fetcher=lambda url: "Update: annual inflation was 2.1 per cent.",
        )
        self.assertEqual(result["status"], "verified")

    def test_reports_a_quote_missing_from_the_page(self):
        result = verify_quote(
            "https://example.org/release",
            "Annual inflation was 2.1 percent.",
            fetcher=lambda url: "A different release is on this page.",
        )
        self.assertEqual(result["status"], "not_found")

    def test_reports_unfetchable_sources(self):
        def blocked(url):
            raise OSError("connection refused")

        result = verify_quote(
            "https://example.org/release",
            "Annual inflation was 2.1 percent.",
            fetcher=blocked,
        )
        self.assertEqual(result["status"], "unfetchable")

    def test_verifies_quotes_in_non_latin_scripts(self):
        result = verify_quote(
            "https://example.org/release",
            "예산안이 통과됐다.",
            fetcher=lambda url: "국회 보도자료: 예산안이 통과됐다.",
        )
        self.assertEqual(result["status"], "verified")


if __name__ == "__main__":
    unittest.main()
