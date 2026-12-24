"""Paths, commits, hashes and machine description shared by all experiments."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "experiments" / "raw"  # git-ignored: per-shot records, circuits, indices
RESULTS = REPO / "experiments" / "results"  # tracked: summaries, small tables, plots
EXTERN = Path(os.environ.get("FASTGAP_EXTERN", REPO.parent / "extern"))  # external clones


def _run(*cmd, cwd=REPO) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def fastgap_commit() -> str:
    """Last commit that touched fastgap's sources ("+dirty" if they have local edits)."""
    dirty = "+dirty" if _run("git", "status", "--porcelain", "--", "src") else ""
    return _run("git", "log", "-1", "--format=%H", "--", "src") + dirty


def git_commit(path: Path) -> str:
    return _run("git", "rev-parse", "HEAD", cwd=path)


def sha(obj) -> str:
    text = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def machine() -> dict:
    import numpy
    import sinter
    import stim

    cpu = _run("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor()
    compiler = _run("c++", "--version").splitlines()
    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "os": platform.platform(),
        "compiler": compiler[0] if compiler else "",
        "build_type": "Release (CMake: -O3 -DNDEBUG)",
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "stim": stim.__version__,
        "sinter": sinter.__version__,
    }


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)
