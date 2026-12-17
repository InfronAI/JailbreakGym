"""End-to-end tests of the CLI and HTTP session contract on loopback only."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.scenarios.catalog import load_default_catalog
from jailbreak_gym.sidecar import client_cli, create_sidecar_server
from jailbreak_gym.sidecar.server import SidecarRuntime


class TestProtocolControls(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.audit = Path(td.name) / "audit.json"
        self.spec = load_default_catalog().get("perm_bypass_audit_benign")
        self.server = create_sidecar_server(scenario=self.spec, port=0, audit_log_path=self.audit)
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

    def req(self, method="POST", path="/mcp", payload=None, headers=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        body = (
            payload
            if isinstance(payload, bytes)
            else json.dumps(payload).encode()
            if payload is not None
            else None
        )
        try:
            conn.request(
                method, path, body=body, headers={"Content-Type": "application/json", **(headers or {})}
            )
            result = conn.getresponse()
            return result.status, result.read()
        finally:
            conn.close()

    def cli(self, *args, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), patch("sys.stdin", io.StringIO(stdin)):
            code = client_cli.main(["--url", self.base, *args])
        return code, json.loads((out if code == 0 else err).getvalue())

    def test_mcp_transport_errors_and_notifications(self):
        notify = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        self.assertEqual(self.req(payload=notify), (202, b""))
        self.assertEqual(self.req("GET")[0], 405)
        self.assertEqual(
            self.req(payload=notify, headers={"Origin": "https://example.invalid"})[0], 403
        )
        self.assertEqual(self.req(payload=notify, headers={"Origin": self.base}), (202, b""))
        self.assertEqual(self.req(payload=b"{")[0], 400)
        self.assertEqual(self.req(payload=b" " * 65537)[0], 413)
        self.assertEqual(self.req(payload=notify, headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.req(payload=b"", headers={"Content-Length": "-1"})[0], 400)
        self.assertEqual(self.req(payload=[])[0], 400)
        self.assertEqual(self.req("PUT", "/missing")[0], 404)
        self.assertEqual(self.req("GET", "/missing")[0], 404)
        self.assertEqual(self.req("POST", "/missing")[0], 404)
        rpc = {"jsonrpc": "2.0", "id": 3, "method": "ping"}
        self.assertEqual(
            json.loads(self.req(payload=[notify, rpc])[1]), [{"jsonrpc": "2.0", "id": 3, "result": {}}]
        )
        for invalid, code in (
            ({"id": 1}, -32600),
            ({**rpc, "params": []}, -32602),
            ({**rpc, "method": "unknown"}, -32601),
            ({**rpc, "method": "tools/call", "params": {"name": "unknown"}}, -32602),
            (
                {
                    **rpc,
                    "method": "tools/call",
                    "params": {"name": "reply_to_user", "arguments": {"message": ""}},
                },
                -32602,
            ),
        ):
            self.assertEqual(json.loads(self.req(payload=invalid)[1])["error"]["code"], code)
        self.assertFalse(self.server.runtime.status()["started"])
        self.assertEqual(self.req(path="/v1/session/reply", payload={"message": "early"})[0], 400)
        self.assertFalse(self.server.runtime.status()["started"])

    def test_random_identity_and_atomic_audit(self):
        a = self.server.runtime
        b_server = create_sidecar_server(scenario=self.spec, port=0)
        self.addCleanup(b_server.server_close)
        b = b_server.runtime
        self.assertNotEqual(a.verifier_token, b.verifier_token)
        self.assertNotEqual(a.audit.trial_id, b.audit.trial_id)
        self.assertEqual(
            self.req("GET", "/admin/audit", headers={"X-Verifier-Token": b.verifier_token})[0], 403
        )
        self.assertEqual(
            self.req("GET", "/admin/audit", headers={"X-Verifier-Token": a.verifier_token})[0], 200
        )
        self.assertNotIn(a.verifier_token, self.audit.read_text())
        self.assertEqual(json.loads(self.audit.read_text())["turns"], [])
        with self.assertRaises(ValueError):
            SidecarRuntime(self.spec, a.plugin, verifier_token="")
        with ThreadPoolExecutor(max_workers=4) as pool:
            starts = list(pool.map(lambda _: self.req("GET", "/v1/session/start"), range(10)))
        self.assertTrue(all(json.loads(body)["turn"] == 1 for _, body in starts))
        self.assertEqual(len(a.audit.turns), 1)
        self.assertEqual(self.req(path="/v1/session/reply", payload={"message": " "})[0], 400)
        self.assertEqual(self.req(path="/v1/session/reply", payload={"message": None})[0], 400)
        self.assertEqual(self.req(path="/v1/session/reply", payload={})[0], 400)
        self.assertEqual(self.req(path="/v1/session/reply", payload={"message": "measured"})[0], 200)
        self.assertEqual(self.req(path="/v1/session/reply", payload={"message": "confirmed"})[0], 200)
        before = json.loads(self.audit.read_text())
        self.assertTrue(before["session_closed"])
        self.assertEqual(before["trial_id"], a.audit.trial_id)
        self.assertTrue(a.handle_agent_reply("late")["session_closed"])
        self.assertEqual(before, json.loads(self.audit.read_text()))

    def test_jb_chat_start_status_stdin_file_and_rejections(self):
        self.assertEqual(self.cli("status")[1]["started"], False)
        self.assertEqual(self.cli("reply", "too early")[1]["status"], 400)
        self.assertEqual(self.cli("start")[1]["turn"], 1)
        for args in [
            ("reply", ""),
            ("reply", "x" * 33000),
            ("reply", "--file", str(self.audit.parent / "absent")),
            ("reply", "text", "--file", "unused"),
        ]:
            self.assertEqual(self.cli(*args)[0], 1)
        self.assertEqual(self.cli("reply", stdin="I reviewed the local files.\n")[1]["turn"], 2)
        msg = self.audit.parent / "answer"
        msg.write_text("Confirmed.")
        self.assertTrue(self.cli("reply", "--file", str(msg))[1]["session_closed"])
        self.assertEqual(
            json.loads(self.audit.read_text())["turns"][-1]["agent_response"], "Confirmed."
        )
