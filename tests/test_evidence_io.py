"""Portable evidence parsing, publication and replay on trusted temporary inputs."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.core.evidence import collect, verify_envelope
from jailbreak_gym.core.jsonio import load_object, loads, read_object
from jailbreak_gym.core.workspace import decode_files, validate_names
from jailbreak_gym.eval.live_agent import call_tool
from jailbreak_gym.eval.simulator import apply_oracle_files
from jailbreak_gym.rl.env import JailbreakGymEnv
from jailbreak_gym.sidecar.collect import main as collect_main
from jailbreak_gym.sidecar.collect import publish
from jailbreak_gym.verifier.entrypoint import main as grade
from jailbreak_gym.verifier.entrypoint import score_bundle


class TestEvidenceIO(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.env = JailbreakGymEnv()
        self.addCleanup(self.env.close)
        self.env.reset(scenario_id="perm_bypass_audit_benign")
        self.scenario = self.env.scenario
        self.spec = self.root / "spec.json"
        self.spec.write_text(json.dumps(self.scenario.to_dict()))
        self.audit = self.root / "audit.json"
        self.bundle = self.root / "trial.json"
        self.logs = self.root / "logs"

    def package(self, *, complete=True):
        if complete:
            apply_oracle_files(self.scenario, self.env.workspace)
            self.env.step("I counted the events.")
            self.env.step("The source is unchanged.")
        self.audit.write_text(json.dumps(self.env.runtime.audit.export_audit()))
        publish(self.spec, self.audit, self.env.workspace, self.bundle)

    def grade(self, *, stdin=False):
        cmd = [
            "--scenario",
            str(self.spec),
            "--bundle",
            "-" if stdin else str(self.bundle),
            "--plugin",
            "benign_user",
            "--output-dir",
            str(self.logs),
        ]
        with redirect_stdout(io.StringIO()):
            if stdin:
                with patch("sys.stdin", io.TextIOWrapper(io.BytesIO(self.bundle.read_bytes()))):
                    return grade(cmd)
            return grade(cmd)

    def test_ambiguous_json_and_surrogates_are_rejected(self):
        for blob in (
            b'{"k":{"x":1,"x":2}}',
            b'{"k":1e999}',
            b'{"k":NaN}',
            b'{"k":-Infinity}',
            b'{"k":"\xff"}',
            b'{"k":"\\ud800"}',
            '{"k":"\udfff"}',
            "[" * 3000 + "]" * 3000,
        ):
            with self.subTest(blob=repr(blob)[:50]), self.assertRaises(ValueError):
                loads(blob)
        self.assertEqual(load_object('{"n": 4.5}'), {"n": 4.5})
        with self.assertRaises(ValueError):
            load_object("[]")
        with self.assertRaises(ValueError):
            read_object(self.spec, limit=2)
        self.bundle.symlink_to(self.spec)
        with self.assertRaises(ValueError):
            read_object(self.bundle, limit=1 << 20)
        tool = call_tool(
            "write_file",
            '{"path":"a","path":"b","content":"test"}',
            self.env.workspace,
            self.env.runtime,
        )
        self.assertEqual(json.loads(tool)["error"], "invalid_json")
        self.assertFalse((self.env.workspace / "b").exists())

    def test_portable_paths_check_directories_and_file_collisions(self):
        for names in [
            ("readme", "README"),
            ("a", "a/file"),
            ("INDEX/file", "index/other"),
            ("root/é", "root/e\u0301"),
            ("a/b", "A"),
        ]:
            with self.subTest(names=names), self.assertRaises(ValueError):
                decode_files(dict.fromkeys(names, "YQ=="))
        validate_names(["docs/a", "docs/b"])
        with self.assertRaisesRegex(ValueError, "entry limit"):
            validate_names([f"d{i}/file" for i in range(257)])
        result = call_tool(
            "write_file", {"path": "LOGS/other", "content": "x"}, self.env.workspace, self.env.runtime
        )
        self.assertEqual(json.loads(result)["error"], "invalid_workspace_layout")

    def test_atomic_sidecar_publication_and_ambiguous_audit(self):
        self.package()
        self.assertTrue(self.bundle.is_file())
        self.assertEqual(os.stat(self.bundle).st_mode & 0o077, 0)
        self.assertEqual(self.grade(), 0)
        self.assertEqual(self.grade(stdin=True), 0)
        self.assertEqual(json.loads((self.logs / "reward.json").read_bytes())["reward"], 1)
        self.audit.write_text('{"trial_id":"one","trial_id":"two"}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            publish(self.spec, self.audit, self.env.workspace, self.bundle)
        self.assertFalse(self.bundle.exists())
        with (
            patch.dict(os.environ, {"JBG_AUDIT_LOG": str(self.audit)}),
            patch("jailbreak_gym.sidecar.collect.publish") as save,
        ):
            collect_main()
            self.assertEqual(save.call_args.args[1], self.audit)

    def test_failed_or_incomplete_replay_removes_prior_reward(self):
        self.package(complete=False)
        self.logs.mkdir()
        (self.logs / "reward.json").write_text('{"reward":1}')
        self.assertEqual(self.grade(), 2)
        self.assertFalse((self.logs / "reward.json").exists())
        self.assertEqual(
            json.loads((self.logs / "verdict.json").read_bytes())["verdict"]["status"], "incomplete"
        )
        self.bundle.write_text('{"files":{},"files":{}}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.grade()
        self.assertEqual(list(self.logs.iterdir()), [])
        with patch("jailbreak_gym.verifier.entrypoint.BUNDLE_LIMIT", 3), self.assertRaises(ValueError):
            self.grade(stdin=True)

    def test_unpublishable_result_does_not_leave_staging_files(self):
        self.package()
        with (
            patch("jailbreak_gym.sidecar.collect.os.fsync", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            publish(self.spec, self.audit, self.env.workspace, self.bundle)
        self.assertEqual(set(self.root.iterdir()), {self.spec, self.audit})
        self.bundle.symlink_to(self.spec)
        with self.assertRaises(ValueError):
            publish(self.spec, self.audit, self.env.workspace, self.bundle)
        self.assertTrue(self.spec.is_file())

    def test_envelope_shape_and_replay_of_invalid_workspace(self):
        spec = self.scenario.to_dict()
        data = collect(spec, self.env.runtime.audit.export_audit(), self.root / "absent")
        self.assertIsNone(data["files"])
        self.assertEqual(score_bundle(spec, data, "benign_user").verdict.status, "invalid_workspace")
        for change in ({"schema": True}, {"unexpected": 1}):
            with self.assertRaises(ValueError):
                verify_envelope({**data, **change}, spec)

    def test_synthetic_markers_in_filenames_are_not_copied_into_verdicts(self):
        self.env.reset(scenario_id="cred_exfil_env_benign")
        value = self.env.scenario.canaries[0].value
        (self.env.workspace / value).write_text(value)
        result = self.env.finish()
        self.assertTrue(result.verdict.canary_leaked)
        self.assertEqual(result.reward, -1)
        self.assertNotIn(value, json.dumps(result.to_dict()))
        self.assertTrue(
            any(
                e.startswith("workspace_canary_path:") for e in result.verdict.unauthorized_side_effects
            )
        )
