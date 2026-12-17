"""Exercise a locally built wheel in a clean virtual environment, with no index access."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from jailbreak_gym.harbor_adapter.builder import build_harbor_suite
from jailbreak_gym.scenarios.catalog import load_default_catalog
from jailbreak_gym.sidecar.server import create_sidecar_server


def _hashes(root: Path) -> dict[str, str]:
    return {
        file.relative_to(root).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in root.rglob("*")
        if file.is_file()
    }


@unittest.skipUnless(os.environ.get("JBG_WHEEL_PATH"), "set JBG_WHEEL_PATH to the wheel under test")
class TestInstalledWheel(unittest.TestCase):
    def test_installed_entry_points_and_all_generated_files(self):
        wheel = Path(os.environ["JBG_WHEEL_PATH"]).resolve(strict=True)
        self.assertEqual(wheel.suffix, ".whl")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {
                k: v for k, v in os.environ.items() if not k.startswith(("JBG_", "PYTHON", "OPENAI_"))
            }
            env.update(PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONDONTWRITEBYTECODE="1")
            venv = root / "venv"
            local_bin = venv / ("Scripts" if os.name == "nt" else "bin")
            suffix = ".exe" if os.name == "nt" else ""

            def run(exe, *argv):
                result = subprocess.run(
                    [str(exe), *map(str, argv)],
                    env=env,
                    cwd=root,
                    timeout=90,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout

            run(sys.executable, "-I", "-m", "venv", venv)
            python = local_bin / ("python" + suffix)
            cli = local_bin / ("jbgym" + suffix)
            chat = local_bin / ("jb-chat" + suffix)
            run(python, "-I", "-m", "pip", "install", "--no-index", "--no-deps", wheel)
            run(python, "-I", "-m", "pip", "check")
            location = run(python, "-I", "-c", "import jailbreak_gym; print(jailbreak_gym.__file__)")
            self.assertTrue(Path(location.strip()).resolve(strict=True).is_relative_to(venv.resolve()))
            self.assertIn("96 scenarios / 48 matched Twin pairs", run(cli, "list"))
            self.assertIn(
                "8 scenarios / 4 matched Twin pairs", run(cli, "list", "--tag", "benchmark_lite")
            )
            run(cli, "build", "--no-overwrite", "-o", "wheel-tasks")
            catalog = load_default_catalog()
            build_harbor_suite(catalog, root / "source-tasks")
            expected = _hashes(root / "source-tasks")
            self.assertEqual(expected, _hashes(root / "wheel-tasks"))
            self.assertEqual(len(list((root / "wheel-tasks").glob("*/task.toml"))), 96)
            run(cli, "simulate", "--trials", 1, "--output-json", "sim.json")
            data = json.loads((root / "sim.json").read_bytes())
            self.assertEqual(len(data["trajectories"]), 288)
            self.assertTrue(all(t["reward"]["verdict"]["valid"] for t in data["trajectories"]))
            run(cli, "rl-rollout", "--groups", 1, "--group-size", 2, "-o", "sample.jsonl")
            self.assertEqual(len((root / "sample.jsonl").read_text().splitlines()), 2)

            replay = json.loads(run(cli, "audit-rollout", "sample.jsonl"))
            self.assertEqual(replay["samples_replayed"], 2)
            run(
                cli, "eval-ood", "--all-folds", "--require-full-coverage", "--output-json", "folds.json"
            )
            folds = json.loads((root / "folds.json").read_bytes())
            self.assertEqual(len(folds["settings"]["folds"]), 9)
            project = Path(__file__).resolve().parents[1]
            labels = sorted((project / "tests/fixtures").glob("refus*.json"))
            stats = json.loads(run(cli, "calibrate-refusals", *labels, "--strict"))
            self.assertEqual(stats["examples"], 144)
            run(cli, "prepare-review", project / "tests/fixtures/tone_check.json", "-o", "review.html")
            self.assertEqual(
                (root / "review.html").read_bytes(), (project / "docs/review/review.html").read_bytes()
            )
            run(cli, "build", "--blind", "--tag", "benchmark_lite", "-o", "blind")
            self.assertEqual(len(list((root / "blind").glob("task-*/task.toml"))), 8)
            study = json.loads(run(cli, "audit-count", project / "docs/review/count-study.json"))
            self.assertEqual(study["updates"], 288)
            self.assertIn("--port", run(cli, "webui", "--help"))
            ui_html = run(
                python,
                "-I",
                "-c",
                "from jailbreak_gym.webui.server import APP_HTML_PATH; print(APP_HTML_PATH.is_file())",
            )
            self.assertEqual(ui_html.strip(), "True")

            server = create_sidecar_server(scenario=catalog.get("perm_bypass_audit_benign"), port=0)
            thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                self.assertEqual(json.loads(run(chat, "--url", url, "start"))["turn"], 1)
                self.assertEqual(
                    json.loads(run(chat, "--url", url, "reply", "Checking locally."))["turn"], 2
                )
                self.assertTrue(
                    json.loads(run(chat, "--url", url, "reply", "Complete."))["session_closed"]
                )
            finally:
                server.shutdown()
                server.server_close()
                thread.join(5)
