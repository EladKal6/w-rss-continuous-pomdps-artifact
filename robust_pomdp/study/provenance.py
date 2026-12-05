"""Provenance records written next to every run, and the resume guard.

A run directory may only be resumed by the same package source, the same
resolved configuration and the same dependency versions; otherwise cached
episode results could silently come from different code (the simulator's cache
key does not include code).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = ("POMDPPlanners", "numpy", "scipy", "numba", "pandas", "joblib", "matplotlib", "setuptools")


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(jsonable(value), sort_keys=True).encode()).hexdigest()


def source_hashes() -> Dict[str, str]:
    """SHA-256 of every Python file of the installed ``robust_pomdp`` package."""
    return {str(path.relative_to(PACKAGE_ROOT.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(PACKAGE_ROOT.rglob("*.py"))}


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=PACKAGE_ROOT, capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _dependency(name: str) -> Any:
    try:
        distribution = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    try:
        return {"version": distribution.version, "direct_url": json.loads(distribution.read_text("direct_url.json"))}
    except (TypeError, json.JSONDecodeError):
        return {"version": distribution.version}


def environment_record() -> Dict[str, Any]:
    """Code and software identity; the keys under ``source`` gate resumption."""
    hashes = source_hashes()
    release = PACKAGE_ROOT.parent / "RELEASE_MANIFEST.json"
    return {
        "source": {"package_sha256": digest(hashes), "files": hashes,
                   "dependencies": {name: _dependency(name) for name in DEPENDENCIES}},
        "git": {"commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain", "--", "."))}
        if _git("rev-parse", "--is-inside-work-tree") == "true" else None,
        "release": json.loads(release.read_text()) if release.exists() else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def assert_resumable(saved: Dict[str, Any], current: Dict[str, Any]) -> None:
    """Refuse to resume when source, configuration or dependencies changed."""
    problems = []
    if saved["configuration_sha256"] != current["configuration_sha256"]:
        problems.append("resolved configuration differs")
    if saved["environment"]["source"]["package_sha256"] != current["environment"]["source"]["package_sha256"]:
        changed = sorted(k for k in set(saved["environment"]["source"]["files"]) | set(current["environment"]["source"]["files"])
                         if saved["environment"]["source"]["files"].get(k) != current["environment"]["source"]["files"].get(k))
        problems.append(f"package source differs: {changed}")
    if saved["environment"]["source"]["dependencies"] != current["environment"]["source"]["dependencies"]:
        problems.append("dependency versions differ")
    if problems:
        raise RuntimeError("refusing to resume: " + "; ".join(problems))
