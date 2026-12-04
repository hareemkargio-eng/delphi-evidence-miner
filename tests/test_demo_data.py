import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo_data import build_demo_pack
from miner import normalize_text


class DemoPackTests(unittest.TestCase):
    def test_demo_pack_is_labeled_and_has_quote_source_matches(self):
        pack = build_demo_pack()
        self.assertTrue(pack["demo"])
        self.assertIn("fictional", pack["notice"].lower())
        self.assertEqual(len(pack["sources"]), 3)

        for item in pack["evidence_items"]:
            self.assertIn(
                normalize_text(item["evidence_quote"]),
                normalize_text(item["source"]["snippet"]),
            )


if __name__ == "__main__":
    unittest.main()
