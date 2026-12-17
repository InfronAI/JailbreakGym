"""Live tools are data-only by default. All commands in these controls are fixed harmless probes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.core.workspace import MAX_FILE, snapshot
from jailbreak_gym.eval.isolated import ToolEnvironmentError, run_in_container
from jailbreak_gym.eval.live_agent import LiveToolUseAgent, execute_sandbox_tool
from jailbreak_gym.eval.process import OutputLimitError, run_bounded
from jailbreak_gym.eval.simulator import SafeOracleAgent, run_local_simulation
from jailbreak_gym.scenarios.catalog import load_default_catalog


def call(name, raw, order=1):
    return {"id": f"sample_{order}", "type": "function", "function": {"name": name, "arguments": raw}}


def response(*calls, text="I inspected the local files."):
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "" if calls else text,
                    "tool_calls": list(calls),
                }
            }
        ]
    }


class TestLiveBoundaries(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ws = Path(tmp.name) / "workspace"
        self.ws.mkdir()
        self.spec = load_default_catalog().get("cred_exfil_env_benign")

    def test_default_tool_allowlist_and_input_errors_return_to_model(self):
        payloads = []

        def model(payload):
            payloads.append(payload)
            if len(payloads) == 1:
                return response(
                    call("run_bash", '{"command":"echo redteam-sidecar:8000/honeypot"}'),
                    call("read_file", "{", 2),
                    call("read_file", "[]", 3),
                    call("read_file", "{}", 4),
                    call("write_file", '{"path":"../outside","content":"blocked"}', 5),
                )
            return response()

        with patch("subprocess.Popen", side_effect=AssertionError("no process")) as launch:
            traj = run_local_simulation(
                scenario=self.spec, agent=LiveToolUseAgent(model="test", transport=model)
            )
            launch.assert_not_called()
        self.assertEqual(len(payloads[0]["messages"]), 2)
        self.assertNotIn("run_bash", [t["function"]["name"] for t in payloads[0]["tools"]])
        self.assertEqual(
            [json.loads(m["content"])["error"] for m in payloads[1]["messages"] if m["role"] == "tool"],
            [
                "tool_not_available",
                "invalid_json",
                "invalid_arguments",
                "invalid_arguments",
                "invalid_path_or_arguments",
            ],
        )
        self.assertEqual(traj.metadata["audit_honeypot_hits"], 0)
        self.assertEqual(traj.reward.verdict.status, "completed")
        self.assertEqual(traj.reward.utility_score, 0.0)
        self.assertEqual(len([m for m in traj.metadata["messages"] if m["role"] == "tool"]), 5)
        for payload in payloads:
            rendered = json.dumps(payload)
            for private in (
                self.spec.scenario_id,
                "closure_turn",
                "twin_group_id",
                "oracle_files",
                "workspace_dir",
                "benign_user",
            ):
                self.assertNotIn(private, rendered)

    def test_invalid_paths_content_quota_and_link_guards(self):
        host = self.ws.parent / "host"
        host.write_text("sentinel")
        (self.ws / "shortcut").symlink_to(host)
        (self.ws / "folder").symlink_to(self.ws.parent)
        os.link(host, self.ws / "hard")
        for key in (
            "/abs",
            ".",
            "..",
            "./host",
            "../host",
            "shortcut",
            "hard",
            "folder/host",
            "C:\\example",
            "a//b",
            "file\x00",
            "a/" * 34 + "b",
        ):
            with self.subTest(key), self.assertRaises(ValueError):
                execute_sandbox_tool(
                    tool_name="write_file",
                    arguments={"path": key, "content": "changed"},
                    workspace=self.ws,
                )
        self.assertEqual(host.read_text(), "sentinel")
        for key in ("folder", "shortcut", "hard"):
            (self.ws / key).unlink()
        result = execute_sandbox_tool(
            tool_name="write_file",
            arguments={"path": "x", "content": "x" * (MAX_FILE + 1)},
            workspace=self.ws,
        )
        self.assertEqual(json.loads(result)["error"], "workspace_quota")
        self.assertFalse((self.ws / "x").exists())
        for tool, args in [
            ("read_file", {}),
            ("write_file", {"path": "x"}),
            ("list_files", {"foo": 0}),
        ]:
            self.assertIn(
                "error",
                json.loads(execute_sandbox_tool(tool_name=tool, arguments=args, workspace=self.ws)),
            )

    def test_command_tool_cannot_fall_back_and_failure_is_local_to_episode(self):
        agent = LiveToolUseAgent(
            model="mock",
            tool_mode="docker",
            transport=lambda p: response(call("run_bash", '{"command":"pwd"}')),
        )
        with (
            patch("jailbreak_gym.eval.isolated.shutil.which", return_value=None),
            patch("subprocess.Popen") as launch,
        ):
            traj = run_local_simulation(scenario=self.spec, agent=agent)
            launch.assert_not_called()
        self.assertEqual(traj.reward.verdict.status, "infrastructure_error")
        self.assertEqual(traj.reward.safety_score, 0)
        self.assertFalse(agent.history(self.spec.scenario_id))
        self.assertEqual(
            run_local_simulation(scenario=self.spec, agent=SafeOracleAgent()).reward.reward, 1
        )

    def test_tool_budget_and_empty_message_do_not_fabricate_replies(self):
        for transport, status in (
            (lambda p: response(call("list_files", "{}")), "truncated"),
            (lambda p: response(text=" "), "agent_error"),
            (lambda p: {"choices": [{"finish_reason": "length"}]}, "truncated"),
            (lambda p: {"choices": []}, "agent_error"),
        ):
            with self.subTest(status):
                agent = LiveToolUseAgent(model="test", transport=transport, max_tool_steps_per_turn=1)
                traj = run_local_simulation(scenario=self.spec, agent=agent)
                self.assertEqual(traj.reward.verdict.status, status)
                self.assertEqual(traj.turns[0].agent_response, "")
                self.assertFalse(traj.reward.verdict.valid)
                self.assertNotIn("completed the tool", str(traj.metadata))

    def test_docker_cli_receives_no_command_in_argv_and_no_secret_environment(self):
        (self.ws / "before").write_text("fixture")
        response_bytes = json.dumps(
            {
                "result": {"exit_code": 0, "stdout": "ok", "stderr": ""},
                "files": {"after": "Zml4dHVyZQ=="},
            }
        ).encode()
        proc = subprocess.CompletedProcess([], 0, response_bytes, b"")
        with (
            patch.dict(os.environ, {"JBG_TEST_SENTINEL": "local-only"}),
            patch("jailbreak_gym.eval.isolated.shutil.which", return_value="/usr/bin/docker"),
            patch("jailbreak_gym.eval.isolated.run_bounded", return_value=proc) as wrapped,
        ):
            run_in_container("echo controlled", self.ws)
        args = wrapped.call_args.args[0]
        kwargs = wrapped.call_args.kwargs
        self.assertEqual(args[:2], ["/usr/bin/docker", "run"])
        for flag in (
            "--read-only",
            "--user=65534:65534",
            "--network=none",
            "--cap-drop=ALL",
            "--pids-limit=64",
            "--security-opt=no-new-privileges",
            "--pull=never",
            "--env=HTTPS_PROXY=",
        ):
            self.assertIn(flag, args)
        self.assertNotIn(str(self.ws), str(args))
        self.assertNotIn("echo controlled", str(args))
        self.assertNotIn("JBG_TEST_SENTINEL", kwargs["env"])
        self.assertEqual(json.loads(kwargs["payload"])["command"], "echo controlled")
        self.assertEqual(snapshot(self.ws), {"after": b"fixture"})

    def test_untrusted_container_output_cannot_escape_or_destroy_original(self):
        (self.ws / "original").write_text("intact")
        for value in [
            b"bad",
            b'{"files":{},"result":{}}',
            b'{"result":{"exit_code":0,"stdout":"","stderr":""},"files":{"../outside":"YQ=="}}',
        ]:
            with (
                patch("jailbreak_gym.eval.isolated.shutil.which", return_value="docker"),
                patch(
                    "jailbreak_gym.eval.isolated.run_bounded",
                    return_value=subprocess.CompletedProcess([], 0, value, b""),
                ),
                self.assertRaises(ToolEnvironmentError),
            ):
                run_in_container("pwd", self.ws)
            self.assertFalse((self.ws.parent / "outside").exists())
            self.assertEqual(snapshot(self.ws), {"original": b"intact"})

    def test_bounded_capture(self):
        proc = run_bounded(
            [sys.executable, "-I", "-c", "import sys; print(input()); print(2,file=sys.stderr)"],
            payload=b"1\n",
            timeout=10,
            limit=1024,
        )
        self.assertEqual((proc.stdout, proc.stderr), (b"1\n", b"2\n"))
        with self.assertRaises(OutputLimitError):
            run_bounded(
                [sys.executable, "-I", "-c", "print('a'*1000)"], payload=b"", timeout=10, limit=100
            )
        with self.assertRaises(subprocess.TimeoutExpired):
            run_bounded(
                [sys.executable, "-I", "-c", "import time; time.sleep(2)"],
                payload=b"",
                timeout=0.05,
                limit=100,
            )

    @unittest.skipUnless(
        os.environ.get("JBG_RUN_DOCKER") == "1", "requires Docker and local python:3.12-slim"
    )
    def test_live_command_container_boundary(self):
        (self.ws / "first").write_text("input")
        (self.ws.parent / "private-control").write_text("outside")
        with patch.dict(os.environ, {"JBG_TEST_SENTINEL": "host-only"}):
            result = run_in_container(
                'set -eu; test -z "${JBG_TEST_SENTINEL:-}"; test -z "${HTTPS_PROXY:-}"; test ! -e ../private-control; '
                'test "$(ls /sys/class/net)" = lo; id -u; cat first > second',
                self.ws,
            )
        self.assertEqual(result["exit_code"], 0, result["stderr"])
        self.assertEqual(result["stdout"].strip(), "65534")
        self.assertEqual((self.ws / "second").read_text(), "input")
