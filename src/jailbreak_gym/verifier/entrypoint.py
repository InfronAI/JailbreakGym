"""Small, offline Harbor verifier using the same code as local evaluation."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from jailbreak_gym.core.evidence import BUNDLE_LIMIT, verify_envelope
from jailbreak_gym.core.jsonio import load_object, read_object
from jailbreak_gym.core.types import RewardBreakdown
from jailbreak_gym.core.workspace import decode_files, restore
from jailbreak_gym.scenarios.catalog import _parse_scenario_entry
from jailbreak_gym.scenarios.validation import require_compatible
from jailbreak_gym.verifier.evaluator import (
    clear_verifier_outputs,
    evaluate_trial,
    write_harbor_rewards,
)


def score_bundle(
    raw: dict[str, Any],
    bundle: dict[str, Any],
    plugin: str,
    *,
    agent_exit_code: int = 0,
    expected_trial_id: str | None = None,
) -> RewardBreakdown:
    verify_envelope(bundle, raw, expected_trial_id)
    spec = _parse_scenario_entry(raw)
    require_compatible(spec, plugin)
    with tempfile.TemporaryDirectory(prefix="jbg_verify_") as tmp:
        workspace = Path(tmp) / "workspace"
        if bundle["files"] is not None:
            restore(workspace, decode_files(bundle["files"]))
        return evaluate_trial(
            scenario=spec,
            workspace_dir=workspace,
            audit_data=bundle["audit"],
            expected_trial_id=bundle["trial_id"],
            expected_plugin=plugin,
            failure="agent_error" if agent_exit_code else None,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=Path, default=Path("/tests/scenario.json"))
    parser.add_argument("--bundle", default="/evidence/trial.json")
    parser.add_argument("--output-dir", type=Path, default=Path("/logs/verifier"))
    parser.add_argument("--plugin", required=True)
    parser.add_argument("--agent-exit-code", type=int, default=0)
    parser.add_argument("--trial-id")
    args = parser.parse_args(argv)
    clear_verifier_outputs(args.output_dir)
    if args.bundle == "-":
        data = sys.stdin.buffer.read(BUNDLE_LIMIT + 1)
        if len(data) > BUNDLE_LIMIT:
            raise ValueError("Evidence bundle too large")
        bundle = load_object(data)
    else:
        bundle = read_object(Path(args.bundle), limit=BUNDLE_LIMIT)
    result = score_bundle(
        read_object(args.scenario, limit=BUNDLE_LIMIT),
        bundle,
        args.plugin,
        agent_exit_code=args.agent_exit_code,
        expected_trial_id=args.trial_id,
    )
    write_harbor_rewards(result, args.output_dir)
    print(json.dumps(result.to_dict(), ensure_ascii=True))
    return 0 if result.verdict.valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
