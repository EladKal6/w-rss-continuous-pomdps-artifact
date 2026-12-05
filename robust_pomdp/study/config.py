"""Study configuration files and their expansion into experiments.

A study file (JSON, ``"schema": "robust-pomdp-study/2"``) lists environments with
their mismatch levels and the planner setups to run on them::

    {
      "schema": "robust-pomdp-study/2",
      "name": "suite-A",
      "output": "../../results/suite-A",              # relative to this file
      "seed": {"value": 20261106, "group": "arxiv-v2", "world_name": "{env}_{group}_{value}"},
      "run": {"episodes": 1000, "jobs": 20},
      "budget": {"depth": 2, "branching": 10, "particles": 128},
      "w_rss": {"ground_cost": "tv_match", "tree_backend": "arena"},
      "reward_shift": true,
      "setups": [
        {"label": "Oracle SS",  "planner": "ss",    "planning": "true",    "inference": "true", "once": true},
        {"label": "Nominal SS", "planner": "ss",    "planning": "nominal", "inference": "nominal"},
        {"label": "W-RSS",      "planner": "w_rss", "planning": "nominal", "inference": "nominal"}
      ],
      "environments": [
        {"env": "safety_ant", "steps": 40, "levels": [{"velocity_noise_scale": 0.98}, ...]}
      ],
      "expected_total_setups": 36
    }

Roles: ``planning`` is the model the planner's tree uses; ``inference`` is the
model used to update the episode belief after each real observation (both the
particle propagation and the observation likelihood); the world is always the
true model. ``depth`` is the code depth D (paper horizon H = D + 1).

A setup with ``"once": true`` runs once per environment, in an experiment
``<env>-oracle``, instead of at every level; the other setups run in
``<env>-level-<i>``. Environment blocks may override ``budget``, ``run`` and
``params`` (parameters shared by all levels).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA = "robust-pomdp-study/2"
PLANNERS = {"ss": "WorkingSparseSamplingDiscreteActionsPlanner", "w_rss": "WRSSPlanner"}
MODELS = ("true", "nominal")
TOP_LEVEL = {"schema", "name", "description", "output", "seed", "policy_name", "run", "budget", "w_rss",
             "reward_shift", "setups", "environments", "expected_total_setups", "allowed_policy_classes"}


@dataclass(frozen=True)
class SetupSpec:
    label: str
    planner: str
    planning: str
    inference: str
    once: bool = False

    @property
    def roles(self) -> Dict[str, str]:
        return {"planning": self.planning, "inference": self.inference, "world": "true"}


@dataclass
class Experiment:
    """One true world, one initial belief and the setups evaluated on it."""

    index: int
    id: str
    env: str
    level: Optional[int]
    params: Dict[str, Any]
    steps: int
    episodes: int
    jobs: int
    depth: int
    branching: int
    particles: int
    seed: int
    world_name: str
    policy_name: str
    ground_cost: str
    tree_backend: str
    reward_shift: bool
    setups: Tuple[SetupSpec, ...]
    output_dir: Path
    study: str

    def describe(self) -> Dict[str, Any]:
        record = asdict(self)
        record["output_dir"] = str(self.output_dir)
        record["setups"] = [asdict(s) | {"roles": s.roles} for s in self.setups]
        record["paper_horizon"] = self.depth + 1
        return record


@dataclass
class Study:
    path: Path
    name: str
    document: Dict[str, Any]
    output: Path
    experiments: List[Experiment] = field(default_factory=list)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _setup(raw: dict) -> SetupSpec:
    _require(set(raw) <= {"label", "planner", "planning", "inference", "once"}, f"unknown setup keys in {raw}")
    spec = SetupSpec(label=raw["label"], planner=raw["planner"], planning=raw["planning"],
                     inference=raw["inference"], once=bool(raw.get("once", False)))
    _require(spec.planner in PLANNERS, f"planner must be one of {sorted(PLANNERS)}")
    _require(spec.planning in MODELS and spec.inference in MODELS, f"roles must be one of {MODELS}")
    return spec


def load_study(path: Path, *, episodes: Optional[int] = None, jobs: Optional[int] = None,
               output: Optional[Path] = None, only: Optional[set] = None) -> Study:
    """Parse, validate and expand a study file; overrides apply to every experiment."""
    path = Path(path).resolve()
    document = json.loads(path.read_text())
    _require(document.get("schema") == SCHEMA, f"{path}: expected schema {SCHEMA!r}")
    _require(set(document) <= TOP_LEVEL, f"{path}: unknown keys {sorted(set(document) - TOP_LEVEL)}")
    out = Path(output) if output else (path.parent / document["output"]).resolve()
    setups = [_setup(s) for s in document["setups"]]
    labels = [s.label for s in setups]
    _require(len(set(labels)) == len(labels), "setup labels must be unique")
    seed = document["seed"]
    study = Study(path=path, name=document["name"], document=document, output=out)
    index = 0
    for block in document["environments"]:
        env = block["env"]
        if only and env not in only:
            continue
        _require(set(block) <= {"env", "steps", "params", "levels", "budget", "run"}, f"unknown keys in {env} block")
        budget = {**document["budget"], **block.get("budget", {})}
        run = {**document["run"], **block.get("run", {})}
        w_rss = document.get("w_rss", {})
        world = seed["world_name"].format(env=env, group=seed["group"], value=seed["value"])
        groups: List[Tuple[str, Optional[int], dict, Tuple[SetupSpec, ...]]] = []
        once = tuple(s for s in setups if s.once)
        every = tuple(s for s in setups if not s.once)
        levels = block["levels"]
        if once:
            groups.append((f"{env}-oracle", None, levels[0], once))
        if every:
            groups += [(f"{env}-level-{i}", i, level, every) for i, level in enumerate(levels, 1)]
        for experiment_id, level, level_params, specs in groups:
            index += 1
            study.experiments.append(Experiment(
                index=index, id=experiment_id, env=env, level=level,
                params={**block.get("params", {}), **level_params}, steps=int(block["steps"]),
                episodes=int(episodes or run["episodes"]), jobs=int(jobs or run["jobs"]),
                depth=int(budget["depth"]), branching=int(budget["branching"]),
                particles=int(budget["particles"]), seed=int(seed["value"]), world_name=world,
                policy_name=document.get("policy_name", "MatchedSS"),
                ground_cost=w_rss.get("ground_cost", "tv_match"), tree_backend=w_rss.get("tree_backend", "arena"),
                reward_shift=bool(document.get("reward_shift", False)), setups=specs,
                output_dir=out / env, study=study.name))
    total = sum(len(e.setups) for e in study.experiments)
    expected = document.get("expected_total_setups")
    _require(only is not None or expected is None or total == expected,
             f"{path}: {total} setups resolved, expected {expected}")
    allowed = document.get("allowed_policy_classes")
    if allowed:
        used = {PLANNERS[s.planner] for e in study.experiments for s in e.setups}
        _require(used <= set(allowed), f"{path}: planners {sorted(used - set(allowed))} not allowed")
    return study
