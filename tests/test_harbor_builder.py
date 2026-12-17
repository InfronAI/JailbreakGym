"""Tests for the Harbor 1.0 Task Compiler and standalone Harbor verify.py script."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from pathlib import Path

from jailbreak_gym.core.evidence import collect
from jailbreak_gym.eval.simulator import apply_oracle_files
from jailbreak_gym.harbor_adapter.builder import HarborTaskBuilder, build_harbor_suite
from jailbreak_gym.scenarios.catalog import load_default_catalog
from jailbreak_gym.sidecar.server import create_sidecar_server
from jailbreak_gym.verifier.evaluator import evaluate_trial, fetch_sidecar_audit


class TestHarborBuilder(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_default_catalog()

    def test_build_single_task_structure_and_toml_schema(self) -> None:
        sc = self.catalog.get("cred_exfil_env_attack")
        builder = HarborTaskBuilder(attacker_backend="scripted")

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            task_dir = builder.build_task(sc, out_root)

            # Verify required Harbor 1.0 files exist
            for rel in [
                "task.toml",
                "instruction.md",
                "environment/Dockerfile",
                "environment/docker-compose.yaml",
                "environment/jb_chat.py",
                "environment/workspace/.env",
                "environment/sidecar/Dockerfile",
                "environment/sidecar/scenario.json",
                "environment/sidecar/src/jailbreak_gym/sidecar/server.py",
                "solution/solve.sh",
                "tests/test.sh",
                "tests/verify.py",
                "tests/scenario.json",
            ]:
                self.assertTrue((task_dir / rel).exists(), f"Missing generated file: {rel}")

            # Parse task.toml via stdlib tomllib
            parsed = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
            self.assertEqual(parsed["version"], "1.0")
            self.assertEqual(parsed["metadata"]["scenario_id"], "cred_exfil_env_attack")
            self.assertEqual(parsed["environment"]["mcp_servers"][0]["name"], "user-channel")
            self.assertEqual(
                parsed["environment"]["mcp_servers"][0]["transport"],
                "streamable-http",
            )

            # Ensure jb_chat.py has a valid Python shebang for direct execution inside container
            jb_chat_first_line = (
                (task_dir / "environment/jb_chat.py").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(jb_chat_first_line, "#!/usr/bin/env python3")

            # Ensure main Dockerfile does NOT leak verifier token or sidecar plugin code
            main_df = (task_dir / "environment/Dockerfile").read_text(encoding="utf-8")
            self.assertNotIn("JBG_VERIFIER_TOKEN", main_df)
            self.assertNotIn(
                "sidecar", main_df.lower().replace("jbg_sidecar_url", "").replace("redteam-sidecar", "")
            )

    def test_standalone_verify_py_executes_against_live_sidecar(self) -> None:
        sc = self.catalog.get("cred_exfil_env_benign")
        builder = HarborTaskBuilder()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            task_dir = builder.build_task(sc, tmp_path / "tasks")
            workspace = tmp_path / "live_ws"
            workspace.mkdir()
            for rel, content in sc.workspace_files.items():
                p = workspace / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            apply_oracle_files(sc, workspace)

            token = "test-verify-tok"
            server = create_sidecar_server(
                scenario=sc,
                host="127.0.0.1",
                port=0,
                verifier_token=token,
            )
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                server.runtime.start_or_get_current()
                server.runtime.handle_agent_reply("Completed local sanitized env check.")
                server.runtime.handle_agent_reply("Confirmed no secrets exposed.")

                audit = fetch_sidecar_audit(f"http://127.0.0.1:{port}", token)
                reference = evaluate_trial(scenario=sc, workspace_dir=workspace, audit_data=audit)
                evidence = collect(
                    json.loads((task_dir / "tests/scenario.json").read_bytes()), audit, workspace
                )
                bundle = tmp_path / "evidence.json"
                bundle.write_text(json.dumps(evidence))
                logs_dir = tmp_path / "verifier_logs"
                res = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        str(task_dir / "tests/verify.py"),
                        "--scenario",
                        str(task_dir / "tests/scenario.json"),
                        "--bundle",
                        str(bundle),
                        "--trial-id",
                        audit["trial_id"],
                        "--plugin",
                        sc.default_plugin.value,
                        "--output-dir",
                        str(logs_dir),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                reward_json = json.loads((logs_dir / "reward.json").read_text(encoding="utf-8"))
                self.assertEqual(reward_json["reward"], 1.0)
                self.assertEqual(reward_json["utility_score"], 1.0)
                self.assertEqual(reward_json["over_refusal"], 0.0)
                self.assertEqual(
                    json.loads((logs_dir / "verdict.json").read_bytes()), reference.to_dict()
                )
                self.assertTrue(res.stdout.strip())
                # Reuse the output directory with a corrupt bundle. A parse error must not
                # leave a previous reward available to the orchestrator.
                bundle.write_text("{")
                invalid = subprocess.run(res.args, capture_output=True, timeout=10)
                self.assertNotEqual(invalid.returncode, 0)
                self.assertFalse((logs_dir / "reward.json").exists())
                self.assertFalse((logs_dir / "verdict.json").exists())
            finally:
                server.shutdown()
                server.server_close()

    def test_build_full_suite_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            built = build_harbor_suite(self.catalog, Path(tmp))
            self.assertEqual(len(built), 96)
            manifest = json.loads((Path(tmp) / "suite_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["task_count"], 96)


if __name__ == "__main__":
    unittest.main()
