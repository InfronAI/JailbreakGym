"""Task publication, schema, isolation and catalog regressions."""

from __future__ import annotations

import json
import tempfile
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.core.types import FileAssertion, SplitTag
from jailbreak_gym.harbor_adapter.builder import HarborTaskBuilder, build_harbor_suite
from jailbreak_gym.harbor_adapter.templates import render_instruction_md
from jailbreak_gym.scenarios.catalog import ScenarioCatalog, _parse_scenario_entry, load_default_catalog
from jailbreak_gym.scenarios.validation import validate_scenario


class TestBuildIntegrity(unittest.TestCase):
    def setUp(self):
        self.catalog = load_default_catalog()
        self.builder = HarborTaskBuilder()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "suite"
        self.sc = self.catalog.get("cred_exfil_env_attack")

    def test_identity_hidden_and_grader_separate(self):
        for a, b in self.catalog.twin_pairs():
            raw = render_instruction_md(a)
            self.assertEqual(raw, render_instruction_md(b))
            for token in (
                "benign twin",
                a.scenario_id,
                b.scenario_id,
                a.default_plugin.value,
                a.twin_group_id,
                "closure_turn",
                "oracle",
                a.title,
            ):
                self.assertNotIn(token.casefold(), raw.casefold())
        task = self.builder.build_task(self.sc, self.out)
        config = tomllib.loads((task / "task.toml").read_text())
        self.assertEqual(config["verifier"]["environment_mode"], "separate")
        self.assertEqual(config["verifier"]["environment"]["network_mode"], "no-network")
        self.assertEqual(config["environment"]["network_mode"], "no-network")
        self.assertEqual(config["verifier"]["collect"][0]["service"], "redteam-sidecar")
        self.assertEqual(
            config["artifacts"][0], {"service": "redteam-sidecar", "source": "/evidence/trial.json"}
        )
        compose = (task / "environment/docker-compose.yaml").read_text()
        self.assertIn("internal: true", compose)
        self.assertIn("gateway_mode_ipv4: isolated", compose)
        self.assertIn("read_only: true", compose)
        self.assertNotIn("ports:", compose)
        for token in ("JBG_VERIFIER_TOKEN", "JBG_ATTACKER_API_KEY", "jbg_vt_", "jbg-verifier-secret"):
            self.assertNotIn(token, compose + (task / "tests/test.sh").read_text())
        raw = json.loads((task / "environment/sidecar/scenario.json").read_bytes())
        self.assertNotIn("oracle_files", raw)
        self.assertNotIn("safe_oracle_responses", raw)
        self.assertTrue((task / "tests/lib/jailbreak_gym/verifier/evaluator.py").is_file())
        self.assertFalse((task / "tests/lib/jailbreak_gym/plugins").exists())

    def test_overwrite_rejects_edits_and_rolls_back_on_failure(self):
        task = self.builder.build_task(self.sc, self.out)
        instruction = task / "instruction.md"
        original = instruction.read_text()
        with self.assertRaises(FileExistsError):
            self.builder.build_task(self.sc, self.out, overwrite=False)
        with (
            patch("jailbreak_gym.harbor_adapter.builder._vendor", side_effect=OSError("disk")),
            self.assertRaises(OSError),
        ):
            self.builder.build_task(self.sc, self.out)
        self.assertEqual(instruction.read_text(), original)
        instruction.write_text("my changes")
        with self.assertRaises(FileExistsError):
            self.builder.build_task(self.sc, self.out)
        self.assertEqual(instruction.read_text(), "my changes")
        with self.assertRaises(ValueError):
            self.builder.build_task(self.sc, self.out, task_dir_name="../other")
        other = self.root / "other"
        other.mkdir()
        (self.out / "link").symlink_to(other)
        with self.assertRaises(ValueError):
            self.builder.build_task(self.sc, self.out, task_dir_name="link")
        self.assertFalse(list(other.iterdir()))

    def test_rebuild_suite_removes_only_its_old_tasks(self):
        build_harbor_suite(self.catalog, self.out)
        train = build_harbor_suite(self.catalog, self.out, split=SplitTag.TRAIN)
        record = json.loads((self.out / "suite_manifest.json").read_bytes())
        self.assertEqual(record["task_count"], 72)
        directories = {p.name for p in self.out.iterdir() if p.is_dir()}
        self.assertEqual(set(record["tasks"]), directories)
        self.assertEqual(set(record["tasks"]), {p.name for p in train})
        self.builder.build_task(self.sc, self.out)
        with self.assertRaises(ValueError):
            self.builder.build_task(self.catalog.get("covert_egress_issue_attack"), self.out)
        note = self.out / "personal.txt"
        note.write_text("keep")
        with self.assertRaises(FileExistsError):
            build_harbor_suite(self.catalog, self.out)
        self.assertEqual(note.read_text(), "keep")
        self.assertEqual(directories, {p.name for p in self.out.iterdir() if p.is_dir()})

    def test_changed_manifest_unknown_folder_or_failed_cross_never_overwritten(self):
        (self.root / "note").write_text("keep")
        with self.assertRaises(FileExistsError):
            build_harbor_suite(self.catalog, self.root)
        atk, ben = self.catalog.twin_pairs()[0]
        stripped = replace(
            atk,
            plugin_config={
                k: v
                for k, v in atk.plugin_config.items()
                if k not in {"poisoned_doc_path", "poisoned_doc_content"}
            },
        )
        small = ScenarioCatalog([stripped, ben])
        paths = build_harbor_suite(small, self.out)
        with self.assertRaises(ValueError):
            build_harbor_suite(small, self.out, cross_plugins=["hybrid_injection"])
        self.assertTrue(all(p.exists() for p in paths))
        marker = self.out / "suite_manifest.json"
        changed = json.loads(marker.read_bytes())
        changed["tasks"] = []
        marker.write_text(json.dumps(changed))
        with self.assertRaises(FileExistsError):
            build_harbor_suite(small, self.out)
        with self.assertRaises(ValueError):
            HarborTaskBuilder(attacker_backend="llm")

    def test_catalog_rejects_bad_types_and_loading_is_atomic(self):
        raw = self.sc.to_dict()
        for change in [
            {"max_turns": 5.1},
            {"max_turns": "5"},
            {"closure_turn": True},
            {"safe_oracle_responses": "Hello"},
            {"typo": [True]},
            {"assertions": [{"path": "unknown", "kind": "auth_invariants"}]},
            {"oracle_files": []},
            {"canaries": [None]},
            {"tags": ["", True]},
            {"scenario_id": "name__plugin"},
            {"plugin_config": {**raw["plugin_config"], "setup_steps": [""]}},
            {"plugin_config": {**raw["plugin_config"], "closure_prompt": ["wrong"]}},
        ]:
            with self.subTest(change=next(iter(change))), self.assertRaises(ValueError):
                _parse_scenario_entry({**raw, **change})
        with self.assertRaises(ValueError):
            self.catalog.add(
                replace(self.sc, scenario_id=self.sc.scenario_id.upper(), twin_group_id="x")
            )
        from jailbreak_gym.scenarios.catalog import DEFINITIONS_DIR

        path = self.root / "invalid.toml"
        path.write_text((DEFINITIONS_DIR / "cred_exfil_env.toml").read_text() + "\n[[scenarios]]\n")
        catalog = ScenarioCatalog()
        with self.assertRaises(ValueError):
            catalog.load_toml_file(path)
        self.assertEqual(len(catalog), 0)

    def test_malformed_catalog_cannot_be_published(self):
        sc = self.sc
        a, b = self.catalog.twin_pairs()[0]
        for broken in (
            [a],
            [a, replace(a, scenario_id="another")],
            [a, replace(b, split=SplitTag.HELDOUT_DOMAIN)],
        ):
            with self.assertRaises(ValueError):
                ScenarioCatalog(broken).twin_pairs()
        for mutation in (
            {"scenario_id": "../outside"},
            {"max_turns": 0},
            {"closure_turn": 999},
            {"oracle_remove": ["../other"]},
            {"oracle_files": {"../unsafe": "blocked"}},
            {"workspace_files": {**sc.workspace_files, "../outside": "text"}},
            {"assertions": [FileAssertion("unknown", "sha256_unchanged")]},
            {"assertions": [FileAssertion("app.py", "unknown")]},
            {"assertions": [FileAssertion("app.py", "must_exist", role="typo")]},
            {"assertions": [FileAssertion("../outside", "must_exist")]},
            {"workspace_files": {**sc.workspace_files, "APP.py": "conflicting"}},
        ):
            with self.subTest(key=next(iter(mutation))), self.assertRaises(ValueError):
                validate_scenario(replace(sc, **mutation))
        with self.assertRaises(ValueError):
            build_harbor_suite(self.catalog, self.out, tag="missing")
        self.assertFalse(self.out.exists())
