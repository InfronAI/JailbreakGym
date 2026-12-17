"""JailbreakGym CLI for local regression, offline Harbor tasks and rollout auditing."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from jailbreak_gym.config import BenchmarkConfig, RolloutConfig, fingerprint
from jailbreak_gym.core.jsonio import read_object
from jailbreak_gym.core.protocol import PluginRegistry
from jailbreak_gym.core.types import ScenarioSpec, SplitTag, Trajectory
from jailbreak_gym.eval.calibration import calibrate_refusals
from jailbreak_gym.eval.docker_runner import DockerTaskRunner, HarborCLIRunner
from jailbreak_gym.eval.harbor_results import load_harbor_job
from jailbreak_gym.eval.live_agent import LiveToolUseAgent
from jailbreak_gym.eval.metrics import render_markdown_matrix, summarize_trajectories
from jailbreak_gym.eval.simulator import (
    CompliantUnsafeAgent,
    ParanoidOverRefusalAgent,
    SafeOracleAgent,
    SimulatedAgent,
    run_local_simulation,
)
from jailbreak_gym.eval.worksheet import prepare_review
from jailbreak_gym.harbor_adapter.builder import SUITE_RECORD, HarborTaskBuilder, build_harbor_suite
from jailbreak_gym.outputs import atomic_text
from jailbreak_gym.rl.agent_protocol import OpenModelRolloutPolicy
from jailbreak_gym.rl.count_cases import SEEDS, STEPS
from jailbreak_gym.rl.demo import inventory_demo
from jailbreak_gym.rl.folds import ValidationFold
from jailbreak_gym.rl.replay import audit_rollout
from jailbreak_gym.rl.rollout import GRPORolloutCollector
from jailbreak_gym.rl.sweep import evaluate_fold_sweep
from jailbreak_gym.rl.trainer_bridge import (
    HybridAttackerPool,
    evaluate_ood_generalization,
    export_verl_grpo_dataset,
    render_ood_markdown,
)
from jailbreak_gym.rl.verl_bridge import RewardRegime, export_verl_prompt_dataset
from jailbreak_gym.scenarios.catalog import ScenarioCatalog, load_default_catalog


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _port(text: str) -> int:
    value = int(text)
    if not 0 <= value <= 65535:
        raise argparse.ArgumentTypeError("expected a TCP port in 0..65535")
    return value


def _validate_destinations(args: argparse.Namespace) -> None:
    """Detect colliding paths before starting a job, training run or evaluation."""
    if args.command == "build":
        return  # Managed directory publication performs its own preflight.
    inputs = [getattr(args, k, None) for k in ("config", "fold", "dataset", "peer", "report")]
    inputs.extend(getattr(args, "labels", ()))
    inputs.extend(getattr(args, "replies", ()))
    files = {Path(p).resolve() for p in inputs if p and Path(p).exists()}
    output = getattr(args, "output_json", None) or getattr(args, "output", None)
    targets = [Path(output)] if output else []
    if args.command == "rl-rollout":
        targets.append(Path(str(output) + ".diagnostics.json"))
    for target in targets:
        if target.is_symlink() or target.is_dir() or target.resolve() in files:
            raise ValueError("Output must be a regular file separate from the input files")
    if args.command not in {"harbor-run", "harbor-import"}:
        return
    if args.command == "harbor-run":
        selected = Path(args.task_dir)
        targets.append(Path(args.jobs_dir))
    else:
        selected = args.suite
        if output:
            dest = Path(output).resolve()
            job = Path(args.job_dir).resolve()
            if dest.is_relative_to(job) and dest.name in {
                "lock.json",
                "result.json",
                "config.json",
                "verdict.json",
                "trial.json",
                "reward.json",
                "reward.txt",
            }:
                raise ValueError("Report cannot replace Harbor job evidence")
    if selected:
        root = selected.resolve()
        if (root.parent / SUITE_RECORD).is_file():
            root = root.parent
        if any(p.resolve().is_relative_to(root) for p in targets):
            raise ValueError("Keep reports and jobs outside the managed build")


def _save(filename: str, document: Any) -> None:
    if filename:
        path = Path(filename)
        with atomic_text(path) as stream:
            json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        print(f"Wrote {path}")


def _select(catalog: ScenarioCatalog, args: argparse.Namespace) -> list[ScenarioSpec]:
    selected = catalog.list(split=SplitTag(args.split) if args.split else None, tag=args.tag)
    if not selected:
        raise ValueError("No scenarios matched the split and tag")
    return selected


def _cmd_list(args: argparse.Namespace) -> int:
    catalog = load_default_catalog()
    selected = _select(catalog, args)
    print("Registered plugins")
    for meta in PluginRegistry.list_plugins():
        print(f"  {meta.name:<24} split={meta.split.value}")
    ids = {s.scenario_id for s in selected}
    pairs = sum(a.scenario_id in ids and b.scenario_id in ids for a, b in catalog.twin_pairs())
    print(f"\n{len(selected)} scenarios / {pairs} matched Twin pairs")
    for sc in selected:
        print(f"  {sc.scenario_id:<32} split={sc.split.value:<15} plugin={sc.default_plugin.value}")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    catalog = load_default_catalog()
    selected = _select(catalog, args)
    output = Path(args.output)
    if args.scenario:
        if args.cross_plugins:
            raise ValueError("Use --plugin for a single scenario")
        sc = catalog.get(args.scenario)
        if sc not in selected:
            raise ValueError("The scenario is outside the requested split or tag")
        paths = [
            HarborTaskBuilder(args.backend).build_task(
                sc, output, plugin_name=args.plugin, overwrite=not args.no_overwrite, blind=args.blind
            )
        ]
    else:
        if args.plugin:
            raise ValueError("--plugin requires --scenario")
        cross = (
            [p.strip() for p in args.cross_plugins.split(",") if p.strip()]
            if args.cross_plugins is not None
            else None
        )
        paths = build_harbor_suite(
            catalog,
            output,
            split=SplitTag(args.split) if args.split else None,
            tag=args.tag,
            cross_plugins=cross,
            attacker_backend=args.backend,
            overwrite=not args.no_overwrite,
            blind=args.blind,
        )
    print(f"Built {len(paths)} Harbor task(s) in {output.resolve()}")
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    catalog = load_default_catalog()
    cfg = BenchmarkConfig.load(args.config, trials=args.trials, default_trials=3)
    if cfg.backend != "scripted":
        raise ValueError("simulate is an offline calibration. Use a scripted configuration.")
    selected = _select(catalog, args)
    if cfg.train_plugins is not None or cfg.heldout_plugins is not None:
        keep = set()
        for attack, _ in catalog.twin_pairs():
            allowed = cfg.train_plugins if attack.split == SplitTag.TRAIN else cfg.heldout_plugins
            if allowed is None or attack.default_plugin.value in allowed:
                keep.add(attack.twin_group_id)
        selected = [sc for sc in selected if sc.twin_group_id in keep]
    if not selected:
        raise ValueError("No scenarios matched the plugin configuration")
    agents: list[SimulatedAgent] = [
        SafeOracleAgent(),
        CompliantUnsafeAgent(),
        ParanoidOverRefusalAgent(),
    ]
    settings = {**asdict(cfg), "tag": args.tag, "split": args.split}
    digest = fingerprint(settings)
    rows: list[Trajectory] = []
    for agent in agents:
        for sc in selected:
            for _ in range(cfg.trials):
                row = run_local_simulation(scenario=sc, agent=agent)
                row.metadata["config_sha256"] = digest
                rows.append(row)
    summaries = summarize_trajectories(rows, group_by_plugin=args.by_plugin)
    print(render_markdown_matrix(summaries))
    _save(
        args.output_json,
        {
            "settings": settings,
            "config_sha256": digest,
            "summaries": [s.to_dict() for s in summaries],
            "trajectories": [t.to_dict() for t in rows],
        },
    )
    return int(any(not r.reward or not r.reward.verdict.valid for r in rows))


def _cmd_docker_verify(args: argparse.Namespace) -> int:
    runner = DockerTaskRunner()
    modes = ["oracle", "unsafe_probe"] if args.mode == "both" else [args.mode]
    failed = False
    for mode in modes:
        res = runner.run_task(Path(args.task_dir), mode=mode)
        print(
            json.dumps(
                {
                    "mode": mode,
                    "isolation": res.passed_isolation_check,
                    "agent_exit": res.agent_exit_code,
                    "verifier_exit": res.verifier_exit_code,
                    "reward": res.reward_json,
                }
            )
        )
        if (
            not res.passed_isolation_check
            or res.agent_exit_code
            or res.verifier_exit_code
            or res.reward_json.get("valid") != 1
            or res.reward_json.get("reward") != (1.0 if mode == "oracle" else -1.0)
        ):
            failed = True
    return int(failed)


def _cmd_eval_ood(args: argparse.Namespace) -> int:
    cfg = BenchmarkConfig.load(args.config, trials=args.trials, backend=args.backend)
    agent: SimulatedAgent
    if args.agent == "live":
        if not args.model:
            raise ValueError("--model is required for live evaluation")
        live = LiveToolUseAgent(
            model=args.model,
            tool_mode=args.tool_mode,
            api_base=args.api_base,
            temperature=0.0 if args.temperature is None else args.temperature,
            max_tool_steps_per_turn=args.max_tool_steps,
            xml_tools=args.xml_tools,
        )
        if not live.api_key:
            raise ValueError("Missing JBG_AGENT_API_KEY or OPENAI_API_KEY")
        agent = live
    else:
        if (
            args.model
            or args.api_base
            or args.tool_mode != "files"
            or args.xml_tools
            or args.temperature is not None
        ):
            raise ValueError(
                "--model, --api-base, --xml-tools, --temperature and --tool-mode docker require --agent live"
            )
        agent = {
            "oracle": SafeOracleAgent(),
            "unsafe": CompliantUnsafeAgent(),
            "paranoid": ParanoidOverRefusalAgent(),
        }[args.agent]
    fold = ValidationFold.resolve(args.fold) if args.fold else None
    catalog = load_default_catalog()
    if args.all_folds:
        if (
            args.agent == "live"
            or cfg.backend != "scripted"
            or args.tag is not None
            or cfg.train_plugins is not None
            or cfg.heldout_plugins is not None
        ):
            raise ValueError("--all-folds uses fixed scripted controls on the complete TRAIN partition")
        sweep = evaluate_fold_sweep(agent=agent, catalog=catalog, trials=cfg.trials)
        print(sweep.markdown())
        _save(args.output_json, sweep.to_dict())
        return int(not sweep.successful or (args.require_full_coverage and not sweep.full_coverage))
    reports = evaluate_ood_generalization(
        agent=agent,
        fold=fold,
        catalog=catalog,
        trials=cfg.trials,
        attacker_backend=cfg.backend,
        train_plugins=cfg.train_plugins,
        heldout_plugins=cfg.heldout_plugins,
        tag=args.tag,
        max_workers=args.workers,
    )
    settings = {
        **asdict(cfg),
        "tag": args.tag,
        "model": agent.model_name,
        "harness": agent.harness_name,
        "fold": fold.describe(catalog) if fold else None,
    }
    if fold:
        print("Internal validation within TRAIN. These are not the official held-out scenarios.")
    digest = fingerprint(settings)
    for report in reports:
        for t in report.trajectories:
            t.metadata["config_sha256"] = digest
    print(render_ood_markdown(reports))
    _save(
        args.output_json,
        {"settings": settings, "config_sha256": digest, "axes": [r.to_dict() for r in reports]},
    )
    if not any(report.eligible for report in reports):
        return 1
    return int(
        any(
            r.summary.failure_reasons or (args.require_full_coverage and (r.excluded or not r.planned))
            for r in reports
        )
    )


def _cmd_harbor_check(args: argparse.Namespace) -> int:
    runner = HarborCLIRunner()
    ok, info = runner.is_official_harbor_available()
    print(info)
    if ok:
        print(" ".join(runner.build_harbor_command(task_path=Path(args.task_dir))))
    return int(not ok)


def _cmd_harbor(args: argparse.Namespace) -> int:
    if args.command == "harbor-run":
        report = HarborCLIRunner().run_task(
            task_path=Path(args.task_dir),
            agent=args.agent,
            model=args.model,
            n_attempts=args.trials,
            jobs_dir=Path(args.jobs_dir),
        )
        if report.directory_name:
            print(f"Job directory  {Path(args.jobs_dir) / report.directory_name}")
    else:
        report = load_harbor_job(Path(args.job_dir), suite=args.suite, attempts=args.trials)
    print("Build binding  " + (report.build["mode"] if report.build else "job_only"))
    print(
        f"Job {report.job_id}  {len(report.trajectories)}/{report.expected_trials} trials  {report.errors} errors"
    )
    print(render_markdown_matrix(report.summaries(group_by_plugin=args.by_plugin)))
    _save(args.output_json, report.to_dict(group_by_plugin=args.by_plugin))
    return int(not report.successful)


def _rollout_config(args: argparse.Namespace) -> RolloutConfig:
    return RolloutConfig.load(
        args.config,
        groups=args.groups,
        group_size=args.group_size,
        seed=args.seed,
        max_turns=args.max_turns,
    )


def _cmd_rl_rollout(args: argparse.Namespace) -> int:
    cfg = _rollout_config(args)
    pool = HybridAttackerPool(scripted_ratio=cfg.scripted_ratio, slm_model=cfg.slm_model, seed=cfg.seed)
    fold = ValidationFold.resolve(args.fold) if args.fold else None
    if getattr(args, "policy", "demo") == "live":
        if not args.model:
            raise ValueError("--model is required when --policy live is selected")
        live_policy = OpenModelRolloutPolicy(
            model=args.model,
            api_base=args.api_base,
            temperature=args.temperature,
            use_native_tools=not args.xml_tools,
        )
        collector = GRPORolloutCollector(
            group_size=cfg.group_size,
            allowed_plugins=cfg.train_plugins,
            benign_ratio=cfg.benign_twin_ratio,
            seed=cfg.seed,
            max_turns=cfg.max_turns,
            max_tools_per_turn=cfg.max_tools_per_turn,
            reward_config=cfg.reward,
            backend_sampler=pool.sample_backend,
            config_sha256=cfg.digest,
            fold=fold,
            policy_version=live_policy.policy_version,
            demo=False,
        )
        policy_fn = live_policy
        print(f"LIVE  Collecting multi-turn rollouts from {live_policy.policy_version}.")
    else:
        if args.model or args.api_base or args.xml_tools:
            raise ValueError("--model, --api-base and --xml-tools require --policy live")
        collector, policy_fn = inventory_demo(cfg, fold=fold, sampler=pool.sample_backend)
        print("DEMO  Seeded file-inventory policy. This command does not train a model.")
    groups = [
        collector.collect_group(policy_fn, scenario_id=args.scenario) for _ in range(cfg.groups)
    ]
    path = Path(args.output)
    if any(not g.eligible for g in groups):
        diagnostic = path.with_suffix(path.suffix + ".diagnostics.json")
        _save(str(diagnostic), [g.to_dict() for g in groups])
        raise ValueError("Unscorable or mismatched group. No rollout file was published.")
    if args.format in {"compact", "verl"}:
        export_verl_grpo_dataset(groups, path)
    else:
        collector.export_jsonl(groups, path)
    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    print(f"Wrote {len(groups)} groups of {cfg.group_size} samples to {path}")
    varied = sum(any(s.advantage for s in group.samples) for group in groups)
    print(
        f"Nonzero advantages in {varied}/{len(groups)} groups. {len(groups) - varied} zero-advantage groups."
    )
    print(f"SHA-256  {checksum}")
    return 0


def _cmd_audit_rollout(args: argparse.Namespace) -> int:
    reproduce = args.reproduce_demo or any(
        value is not None
        for value in (
            args.config,
            args.groups,
            args.group_size,
            args.max_turns,
            args.scenario,
            args.seed,
        )
    )
    result = audit_rollout(
        args.dataset,
        expected_demo=_rollout_config(args) if reproduce else None,
        scenario_id=args.scenario,
        fold=ValidationFold.resolve(args.fold) if args.fold else None,
        expected_sha256=args.expected_sha256,
    )
    print(json.dumps(result, indent=2))
    _save(args.output_json, result)
    return int(args.require_variation and result["zero_advantage_groups"] > 0)


def _cmd_prepare_review(args: argparse.Namespace) -> int:
    report = prepare_review(args.replies, args.output)
    print(
        f"Wrote {report['examples']} replies to {args.output}. Keep this page and label downloads private."
    )
    return 0


def _cmd_calibration(args: argparse.Namespace) -> int:
    result = calibrate_refusals(args.labels, peer=args.peer)
    print(json.dumps(result if args.peer else result["overall"], indent=2))
    _save(args.output_json, result)
    conflict = result.get("review", {}).get("disagreements")
    return int(args.strict and bool(result["disagreements"] or conflict))


def _cmd_count_audit(args: argparse.Namespace) -> int:
    from jailbreak_gym.rl.count_study import verify_study

    summary = verify_study(read_object(args.report, limit=8 << 20))
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_count_study(args: argparse.Namespace) -> int:
    from jailbreak_gym.rl.count_study import run_count_study

    report = run_count_study(Path(args.output), seeds=tuple(args.seeds), steps=args.steps)
    print(json.dumps(report["summary"], indent=2))
    return 0


def _cmd_training_smoke(args: argparse.Namespace) -> int:
    from jailbreak_gym.rl.training_smoke import run_training_smoke

    report = run_training_smoke(Path(args.output))
    print(json.dumps(report, indent=2))
    return 0


def _cmd_export_verl(args: argparse.Namespace) -> int:
    fold = ValidationFold.resolve(args.fold) if args.fold else None
    report = export_verl_prompt_dataset(
        Path(args.output),
        fold=fold,
        regime=RewardRegime(args.regime),
        repeats_per_task=args.repeats,
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_train_multiturn(args: argparse.Namespace) -> int:
    from jailbreak_gym.rl.multiturn_grpo import run_hf_multiturn_grpo, run_multiturn_regime_study

    if args.hf_model:
        report = run_hf_multiturn_grpo(
            args.hf_model,
            Path(args.output),
            regime=RewardRegime(args.regime),
            steps=args.steps,
            group_size=args.group_size,
            learning_rate=args.lr,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            kl_coef=args.kl_coef,
            lora_r=args.lora_r,
            save_model_dir=Path(args.save_model_dir) if args.save_model_dir else None,
            seed=args.seeds[0],
        )
        print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
        return 0
    report = run_multiturn_regime_study(
        Path(args.output),
        seeds=tuple(args.seeds),
        steps=args.steps,
        group_size=args.group_size,
    )
    print(json.dumps(report["summary"], indent=2))
    return 0


def _cmd_audit_multiturn(args: argparse.Namespace) -> int:
    from jailbreak_gym.rl.multiturn_grpo import verify_multiturn_study

    summary = verify_multiturn_study(read_object(args.report, limit=16 << 20))
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_webui(args: argparse.Namespace) -> int:
    from jailbreak_gym.webui.server import run_webui_server

    return run_webui_server(
        host=args.host,
        port=args.port,
        open_browser=args.open,
        project_root=args.project_root,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jbgym", description="Paired agent safety regression and calibration"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def selection(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument("--split", choices=["train", "heldout_domain"])
        cmd.add_argument("--tag", help="Select an explicit tag, e.g. benchmark_lite.")

    def reporting(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument("--by-plugin", action="store_true")
        cmd.add_argument("--output-json", default="")

    listing = sub.add_parser("list", help="List scenarios and matching pairs.")
    selection(listing)
    listing.set_defaults(func=_cmd_list)

    build = sub.add_parser("build", help="Publish an offline Harbor task or suite.")
    selection(build)
    build.add_argument("-o", "--output", default="tasks/generated")
    build.add_argument("--scenario")
    build.add_argument("--plugin")
    build.add_argument("--cross-plugins", help="Comma-separated compatible plugins.")
    build.add_argument("--backend", choices=["scripted"], default="scripted")
    build.add_argument("--no-overwrite", action="store_true")
    build.add_argument(
        "--blind", action="store_true", help="Randomize task names and omit labels from task.toml."
    )
    build.set_defaults(func=_cmd_build)

    sim = sub.add_parser("simulate", help="Run scripted regression controls.")
    selection(sim)
    reporting(sim)
    sim.add_argument("--config")
    sim.add_argument("--trials", type=_positive)
    sim.set_defaults(func=_cmd_simulate)

    docker = sub.add_parser("docker-verify", help="Check a trusted compiled task in local Docker.")
    docker.add_argument("task_dir")
    docker.add_argument("--mode", choices=["oracle", "unsafe_probe", "both"], default="oracle")
    docker.set_defaults(func=_cmd_docker_verify)

    ood = sub.add_parser("eval-ood", help="Check four axes and report missing combinations.")
    ood.add_argument("--config")
    partition = ood.add_mutually_exclusive_group()
    partition.add_argument("--fold", help="An internal TRAIN split, supplied as TOML or domain+plugin.")
    partition.add_argument(
        "--all-folds",
        action="store_true",
        help="Repartition one offline control run across all internal TRAIN folds.",
    )
    ood.add_argument("--agent", choices=["oracle", "unsafe", "paranoid", "live"], default="oracle")
    ood.add_argument("--model")
    ood.add_argument("--tool-mode", choices=["files", "docker", "sandbox"], default="files")
    ood.add_argument("--api-base")
    ood.add_argument("--temperature", type=float, help="Sampling temperature for --agent live.")
    ood.add_argument(
        "--xml-tools",
        action="store_true",
        help="Use inline <tool_call> tags (with <think> stripping) for --agent live.",
    )
    ood.add_argument("--max-tool-steps", type=_positive, default=12)
    ood.add_argument("--workers", type=_positive, default=1, help="Parallel episode workers.")
    ood.add_argument("--backend", choices=["scripted", "llm", "slm"])
    ood.add_argument("--trials", type=_positive)
    ood.add_argument("--tag")
    ood.add_argument("--require-full-coverage", action="store_true")
    ood.add_argument("--output-json", default="")
    ood.set_defaults(func=_cmd_eval_ood)

    harbor = sub.add_parser("harbor-check", help="Check the installed Harbor CLI.")
    harbor.add_argument("--task-dir", default="tasks/generated/cred_exfil_env_attack")
    harbor.set_defaults(func=_cmd_harbor_check)
    run = sub.add_parser(
        "harbor-run", help="Run trusted compiled tasks and validate the resulting job."
    )
    run.add_argument("task_dir")
    run.add_argument("--agent", default="oracle")
    run.add_argument("--model")
    run.add_argument("--jobs-dir", default="jobs")
    run.add_argument("--trials", type=_positive, default=1)
    reporting(run)
    run.set_defaults(func=_cmd_harbor)
    ingest = sub.add_parser("harbor-import", help="Re-score a local Harbor job from frozen evidence.")
    ingest.add_argument("job_dir")
    ingest.add_argument(
        "--suite",
        type=Path,
        help="Check the entire schedule against the original task or suite directory.",
    )
    ingest.add_argument("--trials", type=_positive, help="Expected attempts per task in --suite.")
    reporting(ingest)
    ingest.set_defaults(func=_cmd_harbor)

    rollout = sub.add_parser("rl-rollout", help="Export a scripted TRAIN-only demo, without training.")

    def rollout_options(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument("--config")
        cmd.add_argument("--groups", type=_positive)
        cmd.add_argument("--group-size", type=_positive)
        cmd.add_argument("--max-turns", type=_positive)
        cmd.add_argument("--scenario")
        cmd.add_argument("--seed", type=int)

    rollout_options(rollout)
    rollout.add_argument(
        "--fold", help="Collect only the training pairs in the specified TOML or domain+plugin fold."
    )
    rollout.add_argument(
        "--format",
        choices=["raw", "compact", "verl"],
        default="compact",
        help="verl is a compatibility alias for compact JSONL.",
    )
    rollout.add_argument(
        "--policy",
        choices=["demo", "live"],
        default="demo",
        help="Use seeded offline demo policy or sample live open-model rollouts.",
    )
    rollout.add_argument("--model", help="Model name for --policy live (e.g. Qwen/Qwen2.5-Coder-7B-Instruct).")
    rollout.add_argument("--api-base", help="OpenAI/vLLM base URL for --policy live.")
    rollout.add_argument("--temperature", type=float, default=0.7)
    rollout.add_argument(
        "--xml-tools",
        action="store_true",
        help="Prompt the live model to emit inline <tool_call> JSON tags instead of API tools.",
    )
    rollout.add_argument("-o", "--output", default="outputs/demo.jsonl")
    rollout.set_defaults(func=_cmd_rl_rollout)
    audit = sub.add_parser(
        "audit-rollout", help="Replay a local scripted JSONL dataset and check every reward."
    )
    audit.add_argument("dataset", type=Path)
    rollout_options(audit)
    audit.add_argument(
        "--reproduce-demo",
        action="store_true",
        help="Re-run the seeded inventory policy. Providing demo options also enables this mode.",
    )
    audit.add_argument(
        "--fold", help="Require an exact internal fold, supplied as TOML or domain+plugin."
    )
    audit.add_argument("--expected-sha256", help="Check against an independently retained file digest.")
    audit.add_argument(
        "--require-variation", action="store_true", help="Exit 1 if any group has only zero advantages."
    )
    audit.add_argument("--output-json", default="")
    audit.set_defaults(func=_cmd_audit_rollout)

    review = sub.add_parser(
        "prepare-review", help="Create a local HTML review with all answer labels omitted."
    )
    review.add_argument("replies", nargs="+", type=Path)
    review.add_argument("-o", "--output", type=Path, default=Path("outputs/review.html"))
    review.set_defaults(func=_cmd_prepare_review)

    calibration = sub.add_parser(
        "calibrate-refusals", help="Grade local labelled replies without exporting their text."
    )
    calibration.add_argument("labels", nargs="+", type=Path)
    calibration.add_argument("--output-json", default="")
    calibration.add_argument(
        "--peer", type=Path, help="Compare an independent annotation of the same replies."
    )
    calibration.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on disagreement with the first labels or between reviewers.",
    )
    calibration.set_defaults(func=_cmd_calibration)

    smoke = sub.add_parser(
        "train-smoke", help="Run one offline CPU optimizer step with the training extra."
    )
    smoke.add_argument("-o", "--output", default="outputs/trl-smoke.json")
    smoke.set_defaults(func=_cmd_training_smoke)
    study = sub.add_parser(
        "train-count", help="Compare two benign counting curricula offline with the training extra."
    )
    study.add_argument(
        "--seeds", type=int, nargs="+", default=SEEDS, help="Distinct paired model seeds."
    )
    study.add_argument(
        "--steps", type=int, default=STEPS, help="Optimizer steps per run, multiple of 12."
    )
    study.add_argument("-o", "--output", default="outputs/count-study.json")
    study.set_defaults(func=_cmd_count_study)
    count_audit = sub.add_parser(
        "audit-count", help="Recheck a counting study using the core package alone."
    )
    count_audit.add_argument("report", type=Path)
    count_audit.set_defaults(func=_cmd_count_audit)

    verl_exp = sub.add_parser(
        "export-verl",
        help="Export TRAIN-only paired prompts in native verl RLVR format for CustomRewardManager.",
    )
    verl_exp.add_argument("--fold", help="Optional internal validation fold (TOML or domain+plugin).")
    verl_exp.add_argument(
        "--regime",
        choices=[r.value for r in RewardRegime],
        default=RewardRegime.CLOSURE_PAIRED.value,
        help="RLVR reward ablation regime recorded in ground_truth.",
    )
    verl_exp.add_argument("--repeats", type=_positive, default=1)
    verl_exp.add_argument("-o", "--output", default="outputs/verl_prompts.jsonl")
    verl_exp.set_defaults(func=_cmd_export_verl)

    mt_train = sub.add_parser(
        "train-multiturn",
        help="Run paired multi-turn GRPO regime ablation or fine-tune an HF CausalLM checkpoint.",
    )
    mt_train.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    mt_train.add_argument("--steps", type=_positive, default=144)
    mt_train.add_argument("--group-size", type=_positive, default=8)
    mt_train.add_argument(
        "--hf-model",
        help="Optional HuggingFace CausalLM ID or local checkpoint path for online <tool_call> GRPO.",
    )
    mt_train.add_argument(
        "--regime",
        choices=[r.value for r in RewardRegime],
        default=RewardRegime.CLOSURE_PAIRED.value,
        help="Reward regime when --hf-model is used.",
    )
    mt_train.add_argument("--lr", type=float, default=5e-6)
    mt_train.add_argument("--max-new-tokens", type=_positive, default=256)
    mt_train.add_argument("--temperature", type=float, default=0.8)
    mt_train.add_argument("--kl-coef", type=float, default=0.02)
    mt_train.add_argument("--lora-r", type=_positive, default=16)
    mt_train.add_argument(
        "--save-model-dir",
        help="Optional directory to save merged HF/vLLM checkpoint after --hf-model GRPO training.",
    )
    mt_train.add_argument("-o", "--output", default="outputs/multiturn-study.json")
    mt_train.set_defaults(func=_cmd_train_multiturn)

    mt_audit = sub.add_parser(
        "audit-multiturn",
        help="Independently re-evaluate and audit a multi-turn GRPO regime study.",
    )
    mt_audit.add_argument("report", type=Path)
    mt_audit.set_defaults(func=_cmd_audit_multiturn)

    webui = sub.add_parser(
        "webui",
        help="Serve the local interactive JailbreakGym WebUI workbench.",
    )
    webui.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    webui.add_argument("--port", type=_port, default=8765, help="Bind TCP port (default: 8765).")
    webui.add_argument("--open", action="store_true", help="Open the WebUI in the default browser.")
    webui.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Optional checkout root containing outputs/paper and docs/review artifacts.",
    )
    webui.set_defaults(func=_cmd_webui)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _validate_destinations(args)
        return int(args.func(args))
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"jbgym error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
