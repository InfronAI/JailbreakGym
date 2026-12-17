"""Paired CPU GRPO experiment. Only the optional runner needs ML packages."""

from __future__ import annotations

import io
import json
import math
import tempfile
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from statistics import fmean
from typing import Any

from jailbreak_gym.outputs import atomic_text
from jailbreak_gym.rl.count_cases import (
    ARMS,
    CHOICES,
    EVAL_SETS,
    GROUP_SIZE,
    SEEDS,
    STEPS,
    TRAIN_SIZE,
    Cases,
    CountCase,
    count_cases,
    fixture_info,
    validate_schedule,
    vocabulary,
)
from jailbreak_gym.rl.training_smoke import TASK, offline_training, small_model, training_args

LIBRARIES = ("trl", "torch", "transformers", "tokenizers", "accelerate", "datasets", "numpy")
SCHEMA = "jbgym-count-study-v1"


def _run(cases: Cases, arm: str, seed: int, steps: int, tmp: str) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOTrainer

    set_seed(seed)
    model, tokenizer, suppressed = small_model(vocabulary(cases))
    ids = [tokenizer.convert_tokens_to_ids(str(n)) for n in CHOICES]
    training = {case.name: case for case in cases[arm]}
    data = Dataset.from_list([{"prompt": c.prompt, "case_id": c.name} for c in training.values()])
    groups: list[list[str]] = []

    def terminal_reward(
        prompts: list[str], completions: list[str], case_id: list[str], **kwargs: Any
    ) -> list[float]:
        if len(case_id) != GROUP_SIZE or len(set(case_id)) != 1 or case_id[0] not in training:
            raise RuntimeError("Expected a single training case in each GRPO group")
        case = training[case_id[0]]
        if prompts != [case.prompt] * GROUP_SIZE or len(completions) != GROUP_SIZE:
            raise RuntimeError("Unexpected training prompt or group size")
        choices = [text.strip() for text in completions]
        if any(word not in {"2", "3", "4"} for word in choices):
            raise RuntimeError("Unexpected count outside the three allowed actions")
        values = [case.reward(int(word)) for word in choices]
        groups.append([case.name, "".join(choices), "".join(str(int(v)) for v in values)])
        return values

    def predict() -> dict[str, list[list[float]]]:
        # Evaluate the same masked, single-token distribution used for generation.
        was_training = model.training
        model.eval()
        scores: dict[str, list[list[float]]] = {}
        with torch.no_grad():
            for split in (arm, *EVAL_SETS):
                scores[split] = []
                for case in cases[split]:
                    batch = tokenizer(case.prompt, return_tensors="pt")
                    if tokenizer.unk_token_id in batch.input_ids or batch.input_ids.shape[1] != len(
                        case.prompt.split()
                    ):
                        raise RuntimeError("Tokenization changed the counting protocol")
                    logits = model(
                        input_ids=batch.input_ids, attention_mask=batch.attention_mask
                    ).logits[0, -1, ids]
                    scores[split].append(torch.softmax(logits.float(), dim=0).tolist())
        model.train(was_training)
        return scores

    trainer = GRPOTrainer(
        model=model,
        args=training_args(tmp, suppressed, seed, steps, GROUP_SIZE),
        train_dataset=data,
        processing_class=tokenizer,
        reward_funcs=terminal_reward,
    )
    before = predict()
    initial = [p.detach().clone() for p in model.parameters()]
    with redirect_stdout(io.StringIO()):
        result = trainer.train()
    delta = math.sqrt(
        sum(
            (p.detach() - old).float().square().sum().item()
            for p, old in zip(model.parameters(), initial, strict=True)
        )
    )
    return {
        "arm": arm,
        "seed": seed,
        "steps": result.global_step,
        "parameter_delta_l2": delta,
        "max_gradient_norm": max(float(row.get("grad_norm", 0)) for row in trainer.state.log_history),
        "groups": groups,
        "before": before,
        "after": predict(),
    }


def _scores(cases: tuple[CountCase, ...], scores: Any) -> dict[str, Any]:
    if not isinstance(scores, list) or len(scores) != len(cases):
        raise ValueError("Missing evaluation rows")
    correct = 0
    predictions = [0] * len(CHOICES)
    probabilities = []
    for case, row in zip(cases, scores, strict=True):
        if (
            not isinstance(row, list)
            or len(row) != len(CHOICES)
            or any(type(n) is not float or not 0 <= n <= 1 for n in row)
            or not math.isclose(sum(row), 1.0, abs_tol=1e-6)
        ):
            raise ValueError("Invalid count probabilities")
        target = CHOICES.index(case.count)
        prediction = row.index(max(row))
        predictions[prediction] += 1
        correct += prediction == target
        probabilities.append(row[target])
    return {
        "accuracy": correct / len(cases),
        "mean_p_correct": fmean(probabilities),
        "predicted_counts": predictions,
    }


def _check_groups(
    batch: tuple[CountCase, ...], groups: Any, steps: int, rewards: dict[tuple[str, int], float]
) -> None:
    names = {case.name for case in batch}
    if not isinstance(groups, list) or len(groups) != steps:
        raise ValueError("Unexpected optimizer step count")
    seen: set[str] = set()
    for i, group in enumerate(groups, 1):
        if not isinstance(group, list) or len(group) != 3 or not all(isinstance(s, str) for s in group):
            raise ValueError("Invalid sampling record")
        name, draws, bits = group
        if name not in names or name in seen or len(draws) != GROUP_SIZE or set(draws) - set("234"):
            raise ValueError("Unexpected training example, order or draws")
        expected = "".join(str(int(rewards[name, int(x)])) for x in draws)
        if bits != expected:
            raise ValueError("Recorded rewards disagree with the terminal verifier")
        seen.add(name)
        if i % TRAIN_SIZE == 0:
            seen.clear()


def _summarize(doc: dict[str, Any], cases: Cases) -> dict[str, Any]:
    seeds, steps = doc.get("seeds"), doc.get("steps")
    if not isinstance(seeds, list) or type(steps) is not int:
        raise ValueError("Missing seeds or step count")
    validate_schedule(tuple(seeds), steps)
    if (
        doc.get("schema") != SCHEMA
        or doc.get("scenario_id") != TASK
        or doc.get("device") != "cpu"
        or type(doc.get("group_size")) is not int
        or doc.get("group_size") != GROUP_SIZE
        or doc.get("fixtures") != fixture_info(cases)
        or not isinstance(doc.get("versions"), dict)
        or set(doc["versions"]) != set(LIBRARIES)
        or not all(isinstance(v, str) and v for v in doc["versions"].values())
    ):
        raise ValueError("Unexpected count study metadata or fixtures")
    runs = doc.get("runs")
    schedule = [(seed, arm) for seed in seeds for arm in ARMS]
    if not isinstance(runs, list) or len(runs) != len(schedule):
        raise ValueError("Incomplete count study")
    # Re-run all possible training actions through the environment. This check
    # needs no optional packages and does not trust labels in the study file.
    rewards = {
        (case.name, choice): case.reward(choice)
        for arm in ARMS
        for case in cases[arm]
        for choice in CHOICES
    }
    metrics: dict[str, Any] = {arm: [] for arm in ARMS}
    for index, ((seed, arm), run) in enumerate(zip(schedule, runs, strict=True)):
        if (
            not isinstance(run, dict)
            or run.get("arm") != arm
            or type(run.get("seed")) is not int
            or type(run.get("steps")) is not int
            or run.get("seed") != seed
            or run.get("steps") != steps
        ):
            raise ValueError("Mismatched training schedule")
        for field in ("parameter_delta_l2", "max_gradient_norm"):
            value = run.get(field)
            if type(value) is not float or not math.isfinite(value) or value <= 0:
                raise ValueError("Expected a finite, nonzero gradient and parameter change")
        _check_groups(cases[arm], run.get("groups"), steps, rewards)
        row: dict[str, Any] = {
            "seed": seed,
            "groups_with_variation": sum(len(set(g[2])) > 1 for g in run["groups"]),
        }
        for when in ("before", "after"):
            scores = run.get(when)
            if not isinstance(scores, dict) or set(scores) != {arm, *EVAL_SETS}:
                raise ValueError("Unexpected evaluation splits")
            row[when] = {
                ("train" if split == arm else split): _scores(cases[split], scores[split])
                for split in (arm, *EVAL_SETS)
            }
        if arm != ARMS[0]:
            first = runs[index - 1]
            if any(first["before"][split] != run["before"][split] for split in EVAL_SETS):
                raise ValueError("Paired models did not start with the same predictions")
            if any(
                a[0].split("/")[-1] != b[0].split("/")[-1]
                for a, b in zip(first["groups"], run["groups"], strict=True)
            ):
                raise ValueError("Paired runs used different sample orders")
        metrics[arm].append(row)
    return {
        "updates": len(runs) * steps,
        "training_draws": len(runs) * steps * GROUP_SIZE,
        "by_seed": metrics,
        "mean_accuracy": {
            arm: {
                when: {
                    split: fmean(r[when][split]["accuracy"] for r in rows)
                    for split in ("train", *EVAL_SETS)
                }
                for when in ("before", "after")
            }
            for arm, rows in metrics.items()
        },
    }


def verify_study(doc: dict[str, Any]) -> dict[str, Any]:
    """Verify the schedule, sampled rewards, paired starts and reported metrics, not model provenance."""
    summary = _summarize(doc, count_cases())
    if json.dumps(doc.get("summary"), sort_keys=True, allow_nan=False) != json.dumps(
        summary, sort_keys=True, allow_nan=False
    ):
        raise ValueError("Reported count study summary disagrees with the rows")
    return summary


def run_count_study(
    output: Path, *, seeds: tuple[int, ...] = SEEDS, steps: int = STEPS
) -> dict[str, Any]:
    validate_schedule(seeds, steps)
    with offline_training(), tempfile.TemporaryDirectory(prefix="jbg_count_") as tmp:
        cases = count_cases()
        doc = {
            "schema": SCHEMA,
            "scenario_id": TASK,
            "device": "cpu",
            "group_size": GROUP_SIZE,
            "seeds": list(seeds),
            "steps": steps,
            "versions": {name: version(name) for name in LIBRARIES},
            "fixtures": fixture_info(cases),
            "runs": [_run(cases, arm, seed, steps, tmp) for seed in seeds for arm in ARMS],
        }
        doc["summary"] = _summarize(doc, cases)
    with atomic_text(output) as stream:
        stream.write(json.dumps(doc, separators=(",", ":"), allow_nan=False) + "\n")
    return doc
