import json
import tempfile
import unittest
from pathlib import Path

from delphi import (
    DelphiAPIError,
    DelphiClient,
    SubmissionStore,
    judged_progress,
    normalize_fact,
    normalize_competition_market,
    per_market_submission_limit,
    stable_idempotency_key,
    submission_outcome,
)


ADDRESS = "0x94dbba7c9b44b788a701602ab6d919ff7b7fc38a"


class SubmissionStoreTests(unittest.TestCase):
    def test_normalizes_competition_market_address_shape(self):
        market = normalize_competition_market({
            "address": "0x94dbba7c9b44b788a701602ab6d919ff7b7fc38a",
            "question": "Will turnout reach 50 percent?",
            "odds": {"yes": 0.516056, "no": 0.483944},
            "evidenceCutoffAt": "2026-11-28T06:00:00.000Z",
            "dataSources": ["https://www.bk.admin.ch"],
        })
        self.assertEqual(
            market["marketAddress"],
            "0x94dbba7c9b44b788a701602ab6d919ff7b7fc38a",
        )
        self.assertEqual(market["yes_odds"], 0.516056)

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(
            prefix="delphi-test-"
        )
        self.addCleanup(self.temporary_directory.cleanup)
        self.store = SubmissionStore(
            Path(self.temporary_directory.name) / "submissions.db"
        )

    def test_normalizes_marketing_words_for_deduplication(self):
        first = normalize_fact(
            "The central bank raised rates on November 20, 2026."
        )
        second = normalize_fact(
            "A central bank raised rates November 20 2026."
        )
        self.assertEqual(first, second)

    def test_market_submission_limit_is_tracked_locally(self):
        for index in range(3):
            self.store.record(
                "market-1",
                f"Official event report number {index}",
                ["https://example.com/report"],
                {"status": "ok"},
                f"key-{index}",
            )
        self.assertEqual(self.store.count_for_market("market-1"), 3)

    def test_submitted_market_ids_excludes_duplicates_that_returned_slots(self):
        self.store.record(
            "market-1",
            "Official report",
            ["https://example.com/report"],
            {"status": "ok"},
            "key-1",
        )
        self.store.record(
            "market-2",
            "Duplicate report",
            ["https://example.com/report"],
            {"status": "rejected", "code": "duplicate"},
            "key-2",
            counts_toward_limit=False,
        )
        self.assertEqual(self.store.submitted_market_ids(), {"market-1"})

    def test_market_stance_lock_persists_and_rejects_the_opposite(self):
        self.assertIsNone(self.store.stance_for_market("market-1"))
        self.assertEqual(
            self.store.lock_market_stance("market-1", "supporting"),
            "supporting",
        )
        self.assertEqual(
            self.store.lock_market_stance("market-1", "contradicting"),
            "supporting",
        )
        reopened = SubmissionStore(self.store.database)
        self.assertEqual(
            reopened.stance_for_market("market-1"),
            "supporting",
        )

    def test_legacy_submissions_without_a_stance_are_marked_unknown(self):
        self.store.record(
            "market-1",
            "A previously submitted fact.",
            ["https://example.com/report"],
            {"status": "judged"},
            "legacy-key",
        )
        self.assertEqual(
            self.store.stance_for_market("market-1"),
            "unknown",
        )

    def test_stance_is_recorded_with_submission(self):
        self.store.record(
            "market-1",
            "A dated supporting fact.",
            ["https://example.com/report"],
            {"status": "queued"},
            "key-1",
            stance="supporting",
        )
        self.assertEqual(
            self.store.stance_for_market("market-1"),
            "supporting",
        )

    def test_duplicate_does_not_consume_a_local_slot(self):
        self.store.record(
            "market-1",
            "A fact Delphi already had.",
            [],
            {"status": "rejected", "code": "duplicate"},
            "key-1",
            counts_toward_limit=False,
        )
        self.assertEqual(self.store.count_for_market("market-1"), 0)
        self.store.record(
            "market-1",
            "Another fact.",
            [],
            {"status": "queued"},
            "key-2",
        )
        self.assertEqual(self.store.count_for_market("market-1"), 1)

    def test_duplicate_fact_is_detected_for_one_market(self):
        self.store.record(
            "market-1",
            "The project completed phase three on 2026-10-12.",
            ["https://example.com/original"],
            {"status": "ok"},
            "key-1",
        )
        self.assertTrue(
            self.store.has_duplicate(
                "market-1",
                "Project completed phase three on 2026-10-12.",
            )
        )
        self.assertFalse(
            self.store.has_duplicate(
                "market-1",
                "The project completed phase four on 2026-11-12.",
            )
        )


    def test_evidence_key_is_persisted_across_store_restarts(self):
        self.store.record(
            "market-1",
            "The report was published on 2026-11-30.",
            ["https://example.com/report"],
            {"status": "ok"},
            "key-1",
            evidence_key="evidence-1",
        )
        reopened = SubmissionStore(self.store.database)
        self.assertTrue(reopened.has_evidence("market-1", "evidence-1"))
        self.assertFalse(reopened.has_evidence("market-1", "evidence-2"))
        self.assertFalse(reopened.has_evidence("market-2", "evidence-1"))

    def test_update_response_replaces_the_queued_receipt(self):
        self.store.record(
            "market-1",
            "The report was published on 2026-11-30.",
            ["https://example.com/report"],
            {"status": "queued"},
            "key-1",
        )
        self.store.update_response("key-1", {"status": "judged"})
        row = self.store.all()[0]
        self.assertEqual(json.loads(row["response_json"])["status"], "judged")


class SubmitEvidenceValidationTests(unittest.TestCase):
    def setUp(self):
        self.client = DelphiClient(api_key="test-key")
        self.calls = []

        def fake_multipart(path, **kwargs):
            self.calls.append((path, kwargs))
            return {"submission": {"id": "sub-1"}}

        self.client._multipart_request = fake_multipart

    def test_accepts_one_note_and_one_link(self):
        self.client.submit_evidence(ADDRESS, "A dated fact.", ["https://a.test"])
        self.assertEqual(len(self.calls), 1)

    def test_rejects_more_than_three_items(self):
        with self.assertRaisesRegex(DelphiAPIError, "at most 3 items"):
            self.client.submit_evidence(
                ADDRESS,
                "A dated fact.",
                ["https://a.test", "https://b.test", "https://c.test"],
            )
        self.assertEqual(self.calls, [])

    def test_counts_attachments_toward_the_item_limit(self):
        with self.assertRaisesRegex(DelphiAPIError, "at most 3 items"):
            self.client.submit_evidence(
                ADDRESS,
                "A dated fact.",
                ["https://a.test", "https://b.test"],
                files=["evidence.pdf"],
            )
        self.assertEqual(self.calls, [])

    def test_rejects_empty_note(self):
        with self.assertRaisesRegex(DelphiAPIError, "cannot be empty"):
            self.client.submit_evidence(ADDRESS, "   ", [])
        self.assertEqual(self.calls, [])

    def test_strips_the_note_before_signing_and_sending(self):
        self.client.submit_evidence(
            ADDRESS,
            "  A dated fact.  ",
            ["https://a.test"],
        )
        _, kwargs = self.calls[0]
        self.assertEqual(kwargs["fields"]["note"], "A dated fact.")
        self.assertEqual(
            kwargs["idempotency_key"],
            stable_idempotency_key(ADDRESS, "A dated fact."),
        )


class IdempotencyKeyTests(unittest.TestCase):
    def test_same_submission_reuses_its_key(self):
        self.assertEqual(
            stable_idempotency_key(ADDRESS, "A dated fact."),
            stable_idempotency_key(ADDRESS, "A dated fact."),
        )

    def test_different_notes_get_different_keys(self):
        self.assertNotEqual(
            stable_idempotency_key(ADDRESS, "A dated fact."),
            stable_idempotency_key(ADDRESS, "Another dated fact."),
        )

    def test_key_without_parts_stays_random(self):
        self.assertNotEqual(stable_idempotency_key(), stable_idempotency_key())


class ListSubmissionsTests(unittest.TestCase):
    def setUp(self):
        self.client = DelphiClient(api_key="test-key")

    def test_unwraps_data_envelope(self):
        self.client._request = lambda *args, **kwargs: {
            "data": {"submissions": [{"id": "1"}]}
        }
        self.assertEqual(self.client.list_submissions(), [{"id": "1"}])

    def test_returns_bare_list(self):
        self.client._request = lambda *args, **kwargs: [{"id": "1"}]
        self.assertEqual(self.client.list_submissions(), [{"id": "1"}])

    def test_missing_submissions_key_returns_empty_list(self):
        self.client._request = lambda *args, **kwargs: {"data": {"other": 1}}
        self.assertEqual(self.client.list_submissions(), [])

    def test_reads_the_items_envelope(self):
        self.client._request = lambda *args, **kwargs: {
            "items": [{"id": "1"}],
            "nextCursor": "abc",
        }
        self.assertEqual(self.client.list_submissions(), [{"id": "1"}])

    def test_list_all_follows_the_cursor(self):
        def fake_request(method, path, **kwargs):
            if "cursor=next-page" in path:
                return {"items": [{"id": "2"}], "nextCursor": None}
            return {"items": [{"id": "1"}], "nextCursor": "next-page"}

        self.client._request = fake_request
        self.assertEqual(
            self.client.list_all_submissions(),
            [{"id": "1"}, {"id": "2"}],
        )


class LimitsAndOutcomeTests(unittest.TestCase):
    def test_standing_cap_wins_over_the_default(self):
        self.assertEqual(
            per_market_submission_limit({
                "standing": {"tier": "restricted", "submissionsPerMarket": 1}
            }),
            1,
        )

    def test_top_level_cap_is_used(self):
        self.assertEqual(
            per_market_submission_limit({"submissionsPerMarket": 2}),
            2,
        )

    def test_missing_cap_falls_back_to_three(self):
        self.assertEqual(per_market_submission_limit({}), 3)

    def test_duplicate_returns_the_slot(self):
        outcome = submission_outcome({
            "status": "rejected",
            "code": "duplicate",
            "message": "already submitted",
        })
        self.assertFalse(outcome["countsTowardLimit"])

    def test_other_rejection_still_uses_the_slot(self):
        outcome = submission_outcome({
            "status": "rejected",
            "code": "unverifiable",
        })
        self.assertTrue(outcome["countsTowardLimit"])

    def test_counts_judged_submissions_across_markets(self):
        submissions = [
            {"status": "judged", "markets": [{"marketAddress": "0xA"}]},
            {"status": "judged", "markets": [{"marketAddress": "0xa"}]},
            {"status": "judged", "markets": [{"marketAddress": "0xB"}]},
            {"status": "queued", "markets": []},
        ]
        self.assertEqual(
            judged_progress(submissions),
            {"judged": 3, "markets": 2},
        )


if __name__ == "__main__":
    unittest.main()
