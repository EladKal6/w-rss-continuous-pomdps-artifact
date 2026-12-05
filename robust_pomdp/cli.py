"""Command line interface: ``python -m robust_pomdp <command> ...``.

    dry-run CONFIG     resolve a study and print settings, radii, roles and seeds
    run CONFIG         run a study into a new output directory
    resume CONFIG      continue an interrupted study (same code and configuration only)
    check CONFIG       verify a finished study is complete and consistently seeded
    queue A B          run study A, check it, and only then run study B
    analyze ...        tables and figures from finished studies (see study/analysis.py)

Common options: ``--only safety_ant,sub_hunt`` restricts environments;
``--episodes``/``--jobs``/``--output`` override the configuration (for smoke tests).
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from robust_pomdp.study import runner
from robust_pomdp.study.config import load_study


def _load(args, path=None, output_root=False):
    """Load a study with command-line overrides; for ``queue`` --output is a root directory."""
    path = Path(path or args.config)
    only = {x for x in (args.only or "").split(",") if x} or None
    output = Path(args.output) if getattr(args, "output", None) else None
    if output is not None and output_root:
        output = output / json.loads(path.read_text())["name"]
    return load_study(path, episodes=args.episodes, jobs=args.jobs, output=output, only=only)


def _queue(args) -> int:
    """Suite A, then its completeness gate, then suite B; failures leave B pending."""
    first, second = _load(args, args.first, True), _load(args, args.second, True)
    state_path = Path(args.state) if args.state else first.output.parent / "queue_state.json"
    state = {"first": str(first.output), "second": str(second.output), "events": []}

    def record(event: str, **details) -> None:
        state["events"].append({"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **details})
        state["status"] = event
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        print(f"[queue] {event} {details or ''}", flush=True)

    for name, study in (("first", first), ("second", second)):
        record(f"{name}_started", study=study.name)
        try:
            runner.execute(study, resume=(study.output / "study.json").exists())
        except runner.StopRequested as stop:
            record(f"{name}_stopped", reason=str(stop))
            return 3
        except Exception as error:  # noqa: BLE001 - recorded, then the queue stops
            record(f"{name}_failed", error=repr(error), traceback=traceback.format_exc())
            return 1
        problems = runner.check_complete(study, first if name == "second" else None)
        if problems:
            record(f"{name}_incomplete", problems=problems)
            return 2
        record(f"{name}_complete", study=study.name)
    record("queue_complete")
    return 0


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m robust_pomdp", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("dry-run", "run", "resume", "check"):
        command = commands.add_parser(name)
        command.add_argument("config")
    queue = commands.add_parser("queue")
    queue.add_argument("first")
    queue.add_argument("second")
    queue.add_argument("--state", default=None, help="queue state file (default: next to the first study)")
    analyze = commands.add_parser("analyze")
    analyze.add_argument("studies", nargs="+", help="study configuration files (suite A first)")
    analyze.add_argument("--destination", required=True)
    for command in commands.choices.values():
        command.add_argument("--only", default=None)
        command.add_argument("--episodes", type=int, default=None)
        command.add_argument("--jobs", type=int, default=None)
        command.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    if args.command == "dry-run":
        study = _load(args)
        print("\n".join(runner.describe(study)))
    elif args.command in ("run", "resume"):
        try:
            runner.execute(_load(args), resume=args.command == "resume")
        except runner.StopRequested as stop:
            print(f"[study] stopped: {stop}", flush=True)
            sys.exit(3)
    elif args.command == "check":
        problems = runner.check_complete(_load(args))
        print("\n".join(problems) if problems else "complete")
        sys.exit(1 if problems else 0)
    elif args.command == "queue":
        sys.exit(_queue(args))
    elif args.command == "analyze":
        from robust_pomdp.study import analysis
        analysis.main([_load(args, path, True) for path in args.studies], Path(args.destination))
