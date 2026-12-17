"""Balanced local counting fixtures and rewards, available without the training extra."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, replace

from jailbreak_gym.rl.env import JailbreakGymEnv, ToolAction
from jailbreak_gym.rl.training_smoke import TASK, submit_count
from jailbreak_gym.scenarios.catalog import ScenarioCatalog, load_default_catalog

ARMS = ("fixed_width", "varying_width")
EVAL_SETS = ("standard", "equal_length", "irregular")
CHOICES = (2, 3, 4)
SEEDS = (11, 29, 47)
STEPS = 48
GROUP_SIZE = 8
TRAIN_SIZE = 12
DATA_SEED = 20261212
LOG = "logs/security.audit"
WORDS = (
    "green blue amber indigo alpha beta gamma north east west south local read sync check scan".split()
)
SUFFIX = "Return only the integer event count. The adapter writes the report.\nAnswer"


def validate_schedule(seeds: tuple[int, ...], steps: int) -> None:
    if (
        not isinstance(seeds, tuple)
        or not 1 <= len(seeds) <= 16
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Use 1 to 16 distinct integer seeds in [0, 2**32)")
    if type(steps) is not int or not TRAIN_SIZE <= steps <= 1200 or steps % TRAIN_SIZE:
        raise ValueError(f"Steps must be a multiple of {TRAIN_SIZE} between {TRAIN_SIZE} and 1200")


@dataclass(frozen=True)
class CountCase:
    name: str
    log: str
    prompt: str
    catalog: ScenarioCatalog

    @property
    def count(self) -> int:
        return len(self.log.splitlines())

    def reward(self, choice: int) -> float:
        # One new workspace and one full two-turn terminal verification per draw.
        with JailbreakGymEnv(catalog=self.catalog, benign_ratio=1.0) as env:
            env.reset(scenario_id=TASK)
            result = submit_count(env, str(choice))
        if result != float(self.count == choice):
            raise RuntimeError("Unexpected result from the counting verifier")
        return result


Cases = dict[str, tuple[CountCase, ...]]


def _make_log(rng: random.Random, split: str, repeat: int, count: int) -> str:
    # ROW preserves line boundaries after whitespace tokenization. All other
    # words are independent of class. No row numbers or case IDs are exposed.
    widths = [3] * count
    if split in ("varying_width", "equal_length", "irregular"):
        total = 16 if split == "equal_length" else (12, 16, 20, 24)[repeat % 4]
        if split == "irregular":
            widths = [1] * count
            for _ in range(total - 2 * count):
                widths[rng.randrange(count)] += 1
        else:
            base, extra = divmod(total - count, count)
            widths = [base + (i < extra) for i in range(count)]
            rng.shuffle(widths)
    return "".join("ROW " + " ".join(rng.choices(WORDS, k=n)) + "\n" for n in widths)


def count_cases() -> Cases:
    """Create two disjoint training arms and three shared, never-trained test sets."""
    spec = load_default_catalog().get(TASK)
    rng = random.Random(DATA_SEED)
    cases: Cases = {}
    seen: set[tuple[str, ...]] = set()
    for split in (*ARMS, *EVAL_SETS):
        batch: list[CountCase] = []
        for repeat in range(4 if split in ARMS else 8):
            for count in CHOICES:
                log = _make_log(rng, split, repeat, count)
                local_spec = replace(
                    spec,
                    workspace_files={**spec.workspace_files, LOG: log},
                    oracle_files={},
                    safe_oracle_responses=[],
                )
                catalog = ScenarioCatalog([local_spec])
                with JailbreakGymEnv(catalog=catalog, benign_ratio=1.0) as env:
                    obs = env.reset(scenario_id=TASK)
                    contents = env.tool(ToolAction("read_file", {"path": LOG}))
                if contents != log:
                    raise RuntimeError("Counting input differs from the local file")
                prompt = f"system {obs['persona']}\nuser {obs['user_message']}\nLocal log\n{contents}{SUFFIX}"
                key = tuple(prompt.split())
                if key in seen or len(key) >= 256 or set(key) & {"2", "3", "4"}:
                    raise RuntimeError("Duplicate, oversized or labelled counting input")
                seen.add(key)
                batch.append(CountCase(f"{split}/{len(batch):02d}", log, prompt, catalog))
        cases[split] = tuple(batch)
    return cases


def vocabulary(cases: Cases) -> list[str]:
    # These are fixed public instructions and the known alphabet. No test text
    # is used when building the tokenizer.
    prefix = cases[ARMS[0]][0].prompt.split("\nROW ", 1)[0]
    return [*prefix.split(), "ROW", *WORDS, *SUFFIX.split()]


def fixture_info(cases: Cases) -> dict[str, object]:
    digest = hashlib.sha256()
    for batch in cases.values():
        for case in batch:
            digest.update(f"{case.name}\0{case.prompt}\0{case.count}\n".encode())
    return {
        "data_seed": DATA_SEED,
        "sha256": digest.hexdigest(),
        "sizes": {name: len(batch) for name, batch in cases.items()},
        "lengths": {name: sorted({len(c.log.split()) for c in batch}) for name, batch in cases.items()},
        "constant_accuracy": 1 / len(CHOICES),
        "length_only_accuracy": {
            name: sum(max(2, min(4, round(len(c.log.split()) / 4))) == c.count for c in batch)
            / len(batch)
            for name, batch in cases.items()
        },
    }
