import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


class EvidenceMinerAppTests(unittest.TestCase):
    def test_demo_preview_renders_without_live_api_calls(self):
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=10)
        app.radio[0].set_value("Demo preview").run()
        app.button[0].click().run()

        self.assertEqual(app.exception, [])
        self.assertIn("Evidence brief", [item.value for item in app.subheader])
        self.assertTrue(
            any("Signal board" in item.value for item in app.markdown)
        )


if __name__ == "__main__":
    unittest.main()
