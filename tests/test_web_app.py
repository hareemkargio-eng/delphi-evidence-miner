import json
import os
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from pathlib import Path
from unittest.mock import patch

from web_app import EvidenceMinerHandler


class StandaloneFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            EvidenceMinerHandler,
        )
        cls.thread = threading.Thread(
            target=cls.server.serve_forever,
            daemon=True,
        )
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def test_root_serves_standalone_index_html(self):
        with urlopen(self.base_url + "/") as response:
            page = response.read().decode("utf-8")
        self.assertIn("Evidence Miner — Delphi Agent Arena", page)
        self.assertIn('id="marketList"', page)

    def test_head_root_reports_page_metadata(self):
        request = Request(self.base_url + "/", method="HEAD")
        with urlopen(request) as response:
            self.assertEqual(response.status, 200)
            self.assertIn("text/html", response.headers["Content-Type"])

    def test_health_endpoint_never_returns_secret_values(self):
        with urlopen(self.base_url + "/api/health") as response:
            payload = json.loads(response.read().decode("utf-8"))
        self.assertTrue(payload["ok"])
        self.assertIn("delphiConfigured", payload)
        self.assertIn("serperConfigured", payload)
        self.assertNotIn("apiKey", payload)
        self.assertNotIn("DELPHI_API_ACCESS_KEY", payload)

    def test_submit_rejects_an_undated_note(self):
        request = Request(
            self.base_url + "/api/submit",
            data=json.dumps({
                "marketAddress": "0x" + "1" * 40,
                "note": "A fact with no date.",
                "links": ["https://a.test"],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as raised:
            urlopen(request)
        self.assertEqual(raised.exception.code, 400)
        payload = json.loads(raised.exception.read().decode("utf-8"))
        self.assertIn("date", payload["error"])

    def test_submit_rejects_more_than_three_items_before_calling_delphi(self):
        request = Request(
            self.base_url + "/api/submit",
            data=json.dumps({
                "marketAddress": "0x" + "1" * 40,
                "note": "As of 2026-12-01: a dated fact.",
                "links": [
                    "https://a.test",
                    "https://b.test",
                    "https://c.test",
                ],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as raised:
            urlopen(request)
        self.assertEqual(raised.exception.code, 400)
        payload = json.loads(raised.exception.read().decode("utf-8"))
        self.assertIn("3 items", payload["error"])

    def test_research_rejects_the_placeholder_groq_key(self):
        request = Request(
            self.base_url + "/api/research",
            data=json.dumps({"query": "Will the sample market resolve?"}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "add_your_groq_api_key_here"},
        ):
            with urlopen(self.base_url + "/api/health") as response:
                health = json.loads(response.read().decode("utf-8"))
            self.assertFalse(health["groqConfigured"])

            with self.assertRaises(HTTPError) as raised:
                urlopen(request)
        self.assertEqual(raised.exception.code, 400)
        payload = json.loads(raised.exception.read().decode("utf-8"))
        self.assertIn("GROQ_API_KEY", payload["error"])


if __name__ == "__main__":
    unittest.main()
