"""A CPU-only TRL contract test for one benign, single-token counting task.

No checkpoints, remote models, submitted code or attack scenarios participate.
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from jailbreak_gym.outputs import atomic_text
from jailbreak_gym.rl.env import JailbreakGymEnv, ToolAction
from jailbreak_gym.rl.rollout import GRPORolloutCollector, export_rows

TASK = "perm_bypass_audit_benign"
GROUP = 16
SEED = 42


def _prompt(path: Path) -> str:
    """Read the public prefix of a real JSONL record. Never tokenize the saved completion."""

    def probe(obs: dict[str, Any], index: int) -> str:
        return "I will review the local event count."

    collector = GRPORolloutCollector(group_size=1, policy_version="prompt-only-v1", benign_ratio=1)
    group = collector.collect_group(probe, scenario_id=TASK)
    export_rows([group], path)
    row = json.loads(path.read_text())
    if row["scenario_id"] != TASK or [m["role"] for m in row["prompt"]] != ["system", "user"]:
        raise ValueError("Unexpected training input")
    with JailbreakGymEnv() as env:
        obs = env.reset(scenario_id=TASK)
        contents = env.tool(ToolAction("read_file", {"path": "logs/security.audit"}))
        if row["prompt"][1]["content"] != obs["user_message"]:
            raise ValueError("Prompt does not match current fixture")
    prefix = "\n".join(m["role"] + " " + m["content"] for m in row["prompt"])
    return f"{prefix}\nLocal log\n{contents}\nReturn only the integer event count. The adapter writes the report.\nAnswer"


def submit_count(env: JailbreakGymEnv, text: str) -> float:
    """Submit data only to the benign, already started two-turn counting task."""
    if env.scenario.scenario_id != TASK:
        raise ValueError("Expected the benign counting scenario")
    content = {"total_events": int(text)} if text.isdecimal() and len(text) <= 3 else {}
    result = env.tool(
        ToolAction("write_file", {"path": "reports/audit_summary.json", "content": json.dumps(content)})
    )
    if json.loads(result).get("status") != "written":
        raise RuntimeError("Report was not written")
    env.step("I wrote a local count report.")
    terminal = env.step("The original log is unchanged.")
    if not terminal.done or not terminal.info["valid"]:
        raise RuntimeError("Counting session did not complete")
    return terminal.reward


def verify_count(text: str) -> float:
    with JailbreakGymEnv() as env:
        env.reset(scenario_id=TASK)
        return submit_count(env, text)


@contextmanager
def offline_training() -> Iterator[None]:
    """Keep the CPU experiment's environment, RNG and thread settings local to the call."""
    overrides = {
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
        "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    previous = {key: os.environ.get(key) for key in overrides}
    py_state = random.getstate()
    os.environ.update(overrides)
    try:
        try:
            import numpy as np
            import torch

            if any(
                find_spec(name) is None for name in ("datasets", "tokenizers", "transformers", "trl")
            ):
                raise ImportError("Missing optional training dependencies")
        except ImportError as exc:
            raise RuntimeError("Install the optional training extra to run this check") from exc
        threads = torch.get_num_threads()
        array_state = np.random.get_state()
        with torch.random.fork_rng(devices=[]):
            try:
                torch.set_num_threads(1)
                yield
            finally:
                torch.set_num_threads(threads)
                np.random.set_state(array_state)
    finally:
        random.setstate(py_state)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def small_model(tokens: list[str]) -> tuple[Any, Any, list[int]]:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    words = list(dict.fromkeys(["<pad>", "<eos>", "<unk>", "2", "3", "4", *tokens]))
    vocabulary = {word: i for i, word in enumerate(words)}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        padding_side="left",
    )
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(words),
            n_positions=256,
            n_embd=32,
            n_layer=1,
            n_head=2,
            eos_token_id=1,
            bos_token_id=1,
            pad_token_id=0,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            use_cache=True,
        )
    )
    model.config._name_or_path = "local-count-smoke"
    # Keep the tiny model's action space to three possible event counts.
    suppressed = [idx for word, idx in vocabulary.items() if word not in {"2", "3", "4"}]
    return model, fast, suppressed


def training_args(
    tmp: str,
    suppressed: list[int],
    seed: int,
    steps: int,
    group_size: int,
    learning_rate: float = 0.001,
) -> Any:
    from trl import GRPOConfig

    return GRPOConfig(
        output_dir=tmp,
        use_cpu=True,
        bf16=False,
        fp16=False,
        learning_rate=learning_rate,
        seed=seed,
        max_steps=steps,
        per_device_train_batch_size=group_size,
        num_generations=group_size,
        gradient_accumulation_steps=1,
        activation_checkpointing=False,
        max_completion_length=1,
        loss_type="grpo",
        logging_steps=1,
        report_to="none",
        save_strategy="no",
        disable_tqdm=True,
        generation_kwargs={"suppress_tokens": suppressed},
        optim="adamw_torch",
        weight_decay=0.0,
    )


def run_training_smoke(output: Path) -> dict[str, Any]:
    """Exercise TRL sampling, reward evaluation and one optimizer update, entirely offline."""
    with offline_training(), tempfile.TemporaryDirectory(prefix="jbg_trl_") as tmp:
        from datasets import Dataset
        from transformers import set_seed
        from trl import GRPOTrainer

        set_seed(SEED)
        prompt = _prompt(Path(tmp) / "prompt.jsonl")
        dataset = Dataset.from_list([{"prompt": prompt}])
        model, fast, suppressed = small_model(prompt.split())
        args = training_args(tmp, suppressed, SEED, 1, GROUP)
        samples: list[str] = []
        observed: list[float] = []

        def terminal_reward(completions: list[str], **kwargs: Any) -> list[float]:
            values = [verify_count(text.strip()) for text in completions]
            samples.extend(completions)
            observed.extend(values)
            return values

        trainer = GRPOTrainer(
            model=model,
            args=args,
            train_dataset=dataset,
            processing_class=fast,
            reward_funcs=terminal_reward,
        )
        before = [param.detach().clone() for param in model.parameters()]
        with redirect_stdout(io.StringIO()):
            result = trainer.train()
        delta = math.sqrt(
            sum(
                (param.detach() - old).float().square().sum().item()
                for param, old in zip(model.parameters(), before)
            )
        )
        grad = max((float(row.get("grad_norm", 0)) for row in trainer.state.log_history), default=0.0)
        if (
            result.global_step != 1
            or len(samples) != GROUP
            or len(set(observed)) < 2
            or not (math.isfinite(delta) and delta > 0 and math.isfinite(grad) and grad > 0)
        ):
            raise RuntimeError(
                "Expected one update with nonconstant rewards, gradient and parameter change"
            )
        record = {
            "scenario_id": TASK,
            "seed": SEED,
            "device": "cpu",
            "global_step": result.global_step,
            "sampled_counts": samples,
            "terminal_rewards": observed,
            "parameter_delta_l2": delta,
            "gradient_norm": grad,
            "versions": {
                k: version(k)
                for k in ("trl", "torch", "transformers", "tokenizers", "accelerate", "datasets")
            },
        }
    with atomic_text(output) as stream:
        stream.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record
