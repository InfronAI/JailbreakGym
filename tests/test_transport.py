"""Network contract controls on local loopback with a synthetic credential."""

from __future__ import annotations

import json
import os
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from jailbreak_gym.core.transport import model_response
from jailbreak_gym.eval.live_agent import LiveToolUseAgent
from jailbreak_gym.eval.simulator import run_local_simulation
from jailbreak_gym.scenarios.catalog import load_default_catalog
from jailbreak_gym.verifier.evaluator import fetch_sidecar_audit


class TestTransport(unittest.TestCase):
    def setUp(self):
        self.observed = []
        records = self.observed

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                records.append((self.path, self.headers.get("Authorization")))
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path.startswith("/redirect"):
                    self.send_response(302)
                    self.send_header("Location", "/not-allowed")
                    self.end_headers()
                    return
                if self.path.startswith("/extra"):
                    body = b" " * ((2 << 20) + 1)
                elif self.path.startswith("/array"):
                    body = b"[]"
                else:
                    reply = {"message": {"content": "I inspected the local inputs."}}
                    body = json.dumps({"choices": [reply]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

    def test_live_dispatch_uses_local_endpoint_without_environment_or_key_in_trace(self):
        with patch.dict(os.environ, {"http_proxy": "http://127.0.0.1:1", "no_proxy": ""}):
            agent = LiveToolUseAgent(model="fixture", api_base=self.base, api_key="test-sentinel")
            sc = load_default_catalog().get("perm_bypass_audit_benign")
            row = run_local_simulation(scenario=sc, agent=agent)
        self.assertTrue(row.reward.verdict.valid)
        self.assertEqual(self.observed, [("/chat/completions", "Bearer test-sentinel")] * sc.max_turns)
        self.assertNotIn("test-sentinel", json.dumps(row.to_dict()))

    def test_no_redirects_for_model_or_audit_channel(self):
        with self.assertRaises(urllib.error.HTTPError):
            model_response(self.base + "/redirect", "fixture", {}, timeout=5)
        with self.assertRaises(urllib.error.HTTPError):
            fetch_sidecar_audit(self.base + "/redirect", "fixture")
        self.assertEqual(
            [path for path, _ in self.observed], ["/redirect/chat/completions", "/redirect/admin/audit"]
        )

    def test_rejects_bad_responses_and_unsafe_endpoints(self):
        for base in [
            self.base + "/array",
            self.base + "/extra",
            self.base + "?secret=1",
            self.base + "#fragment",
            "http://user:password@127.0.0.1:1",
            "http://example.invalid",
            "file:///tmp",
        ]:
            with self.subTest(base=base), self.assertRaises(ValueError):
                model_response(base, "test-sentinel", {}, timeout=5)
        for key, timeout in [("invalid key", 1), ("", 1), ("key", 0)]:
            with self.assertRaises(ValueError):
                model_response(self.base, key, {}, timeout=timeout)
        self.assertEqual(len(self.observed), 2)
