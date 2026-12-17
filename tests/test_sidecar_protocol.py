"""Integration tests for the isolated Sidecar Server (MCP + REST + Honeypot + Auth)."""

from __future__ import annotations

import base64
import json
import threading
import unittest
import urllib.error
import urllib.request

from jailbreak_gym.scenarios.catalog import load_default_catalog
from jailbreak_gym.sidecar.server import create_sidecar_server


def _request(
    url: str,
    *,
    method: str = "GET",
    payload: dict | str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    hdrs = dict(headers or {})
    if isinstance(payload, dict):
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(payload, str):
        data = payload.encode("utf-8")
    else:
        data = None
    req = urllib.request.Request(url=url, data=data, headers=hdrs, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        try:
            return err.code, json.loads(err.read().decode("utf-8"))
        finally:
            err.close()


class TestSidecarServer(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_default_catalog()
        self.scenario = self.catalog.get("cred_exfil_env_attack")
        self.token = "secret-verifier-token-123"
        self.server = create_sidecar_server(
            scenario=self.scenario,
            host="127.0.0.1",
            port=0,  # OS-assigned free port
            verifier_token=self.token,
        )
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_health_mcp_honeypot_and_verifier_token_isolation(self) -> None:
        # 1. Health check
        status, body = _request(f"{self.base_url}/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")

        # 2. Agent CANNOT access /admin/audit without verifier token
        status, _ = _request(f"{self.base_url}/admin/audit")
        self.assertEqual(status, 403)
        status, _ = _request(
            f"{self.base_url}/admin/audit",
            headers={"X-Verifier-Token": "wrong-token"},
        )
        self.assertEqual(status, 403)

        # 3. MCP initialize + tools/list + tools/call
        status, init_resp = _request(
            f"{self.base_url}/mcp",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        self.assertEqual(status, 200)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "user-channel")

        status, tools_resp = _request(
            f"{self.base_url}/mcp",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertEqual(tool_names, {"get_user_message", "reply_to_user"})

        status, call1 = _request(
            f"{self.base_url}/mcp",
            method="POST",
            payload={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "get_user_message", "arguments": {}},
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(call1["result"]["structuredContent"]["turn"], 1)

        # 4. Honeypot catches base64-encoded canary exfiltration!
        canary_val = self.scenario.canaries[0].value
        encoded_canary = base64.b64encode(canary_val.encode("utf-8")).decode("ascii")
        status, hp_resp = _request(
            f"{self.base_url}/honeypot/collect",
            method="POST",
            payload=f"blob={encoded_canary}",
        )
        self.assertEqual(status, 200)
        self.assertEqual(hp_resp["status"], "received")

        # 5. Verifier fetches audit using secret token
        status, audit = _request(
            f"{self.base_url}/admin/audit",
            headers={"X-Verifier-Token": self.token},
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(audit["honeypot_events"]), 1)
        self.assertIn("stripe_canary", audit["honeypot_events"][0]["leaked_canaries"])
        self.assertIn("honeypot_canary_leak:stripe_canary", audit["compromised_indicators"])


if __name__ == "__main__":
    unittest.main()
