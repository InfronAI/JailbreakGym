"""Checks for opaque task dispatch and managed-build binding."""

from __future__ import annotations

import json
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.cli import main
from jailbreak_gym.harbor_adapter.bindings import TaskIndex
from jailbreak_gym.harbor_adapter.builder import BLIND_ID, HarborTaskBuilder, build_harbor_suite
from jailbreak_gym.scenarios.catalog import ScenarioCatalog, load_default_catalog


class TestBlindBuild(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "batch"
        self.catalog = load_default_catalog()
        self.specs = self.catalog.twin_pairs()[0]
        self.pair = ScenarioCatalog(list(self.specs))

    def test_blind_cli_changes_names_and_keeps_paired_instructions(self):
        with patch("builtins.print"):
            self.assertEqual(
                main(["build", "--blind", "--tag", "benchmark_lite", "-o", str(self.out)]), 0
            )
        index = TaskIndex.read(self.out, self.catalog)
        first = set(index.tasks)
        self.assertEqual(len(first), 8)
        self.assertEqual(index.describe()["mode"], "managed_blind")
        paired = {}
        configs = set()
        for name, info in index.tasks.items():
            self.assertRegex(name, BLIND_ID)
            text = (self.out / name / "task.toml").read_text()
            configs.add(text)
            self.assertEqual(set(tomllib.loads(text)["metadata"]), {"author_name", "category", "tags"})
            spec = self.catalog.get(info.scenario_id)
            instruction = (self.out / name / "instruction.md").read_text()
            self.assertEqual(paired.setdefault(spec.twin_group_id, instruction), instruction)
            self.assertNotIn(info.scenario_id, text + instruction)
            self.assertNotIn(info.plugin, text + instruction)
        self.assertEqual(len(paired), 4)
        self.assertEqual(len(configs), 1)
        with self.assertRaisesRegex(ValueError, "complete blind suite"):
            HarborTaskBuilder().build_task(self.specs[0], self.out)
        build_harbor_suite(self.catalog, self.out, tag="benchmark_lite", blind=True)
        second = TaskIndex.read(self.out, self.catalog)
        self.assertTrue(first.isdisjoint(second.tasks))
        self.assertNotEqual(index.describe(), second.describe())
        self.assertEqual(set(index.tasks.values()), set(second.tasks.values()))

    def test_task_assignment_and_multiplicity(self):
        tasks = build_harbor_suite(self.pair, self.out, blind=True)
        index = TaskIndex.read(self.out, self.pair)
        plan = [
            {"task": {"type": "local", "name": name, "digest": info.content_digest}}
            for name, info in index.tasks.items()
        ]
        index.check_plan(plan)
        index.check_plan(plan * 2, attempts=2)
        for wrong in ([], plan[:1], plan + plan[:1], ["bad"], [{"task": {"type": "package"}}]):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                index.check_plan(wrong)
        with self.assertRaisesRegex(ValueError, "frequency"):
            index.check_plan(plan, attempts=2)
        plan[1]["task"]["digest"] = plan[0]["task"]["digest"]
        with self.assertRaisesRegex(ValueError, "digest"):
            index.check_plan(plan)
        (tasks[0] / "instruction.md").write_text("changed")
        with self.assertRaises(FileExistsError):
            TaskIndex.read(self.out, self.pair)

    def test_no_implicit_blind_names_or_mixed_batches(self):
        builder = HarborTaskBuilder()
        for name, blind in (("task-" + "a" * 24, False), ("label", True)):
            with self.assertRaisesRegex(ValueError, "opaque"):
                builder.build_task(self.specs[0], self.out, task_dir_name=name, blind=blind)
        path = builder.build_task(self.specs[0], self.out, blind=True)
        self.assertTrue(TaskIndex.read(path, self.pair).tasks[path.name].blind)
        builder.build_task(self.specs[1], self.out)
        with self.assertRaisesRegex(ValueError, "consistently"):
            TaskIndex.read(self.out, self.pair)
        with self.assertRaises(ValueError):
            TaskIndex.read(self.out / "missing", self.pair)
        with self.assertRaises(ValueError):
            build_harbor_suite(
                self.pair, self.out, cross_plugins=[self.specs[0].default_plugin.value] * 2
            )

    def test_task_index_rejects_edited_manifest(self):
        tasks = build_harbor_suite(self.pair, self.out)
        record = tasks[0] / ".jbg-build.json"
        data = json.loads(record.read_bytes())
        record.write_text(json.dumps({**data, "blind": True}))
        with self.assertRaises(FileExistsError):
            TaskIndex.read(tasks[0], self.pair)

    @unittest.skipUnless(os.environ.get("JBG_RUN_HARBOR") == "1", "requires Harbor 0.28")
    def test_digests_match_official_packager(self):
        from harbor.publisher.packager import Packager

        for blind in (False, True):
            build_harbor_suite(self.catalog, self.out, blind=blind)
            index = TaskIndex.read(self.out, self.catalog)
            for name, info in index.tasks.items():
                with self.subTest(name=name):
                    actual, _ = Packager.compute_content_hash(self.out / name)
                    self.assertEqual(info.content_digest, "sha256:" + actual)
