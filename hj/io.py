from __future__ import annotations

import hashlib
import json
import logging
import platform
import re
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hj.types import RunResult

__all__ = [
    "runtime_metadata",
    "write_json_atomic",
    "allocate_run_dir",
    "save_run",
    "load_run",
    "load_runs",
]

logger = logging.getLogger(__name__)
_RUN_DIR_RE = re.compile(r"run_(\d+)$")
_TRACKED_PACKAGES = ("numpy", "scipy", "rebound", "pandas", "pyarrow")


def _git_output(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL, timeout=5
    ).strip()


def runtime_metadata() -> dict[str, Any]:
    pkg_dir = Path(__file__).resolve().parent
    root = pkg_dir.parent
    try:
        commit: str | None = _git_output(root, "rev-parse", "HEAD")
        dirty: bool | None = bool(_git_output(root, "status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None

    source_hash = hashlib.sha256()
    source_files = sorted(
        p
        for ext in ("*.py", "*.c", "*.h")
        for p in pkg_dir.rglob(ext)
        if "__pycache__" not in p.parts
    )
    for path in source_files:
        source_hash.update(path.relative_to(pkg_dir).as_posix().encode())
        source_hash.update(path.read_bytes())

    packages: dict[str, str | None] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            packages[pkg] = version(pkg)
        except PackageNotFoundError:
            packages[pkg] = None

    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "git_commit": commit,
        "git_dirty": dirty,
        "source_sha256": source_hash.hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n")
    tmp_path.replace(path)


def allocate_run_dir(exp_dir: Path | str) -> Path:
    exp_path = Path(exp_dir)
    exp_path.mkdir(parents=True, exist_ok=True)
    indices = [
        int(m.group(1))
        for d in exp_path.iterdir()
        if d.is_dir() and (m := _RUN_DIR_RE.match(d.name)) is not None
    ]
    run_dir = exp_path / f"run_{(max(indices) + 1 if indices else 0):03d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    logger.info("Created new run directory: %s", run_dir)
    return run_dir


def save_run(result: RunResult, run_dir: Path | str) -> Path:
    target_dir = Path(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = target_dir / "results.parquet"
    table = pa.Table.from_pandas(result.df, preserve_index=False)
    pq.write_table(table, parquet_path, compression="snappy")
    metadata = {**result.metadata, "status": "complete"}
    write_json_atomic(target_dir / "metadata.json", metadata)
    return parquet_path


def load_run(run_dir: Path | str) -> RunResult:
    target_dir = Path(run_dir)
    df = pd.read_parquet(target_dir / "results.parquet", engine="pyarrow")
    meta_path = target_dir / "metadata.json"
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return RunResult(df=df, metadata=metadata)


def load_runs(exp_dir: Path | str) -> pd.DataFrame:
    exp_path = Path(exp_dir)
    if not exp_path.exists():
        return pd.DataFrame()
    frames = []
    for f in sorted(exp_path.glob("run_*/results.parquet")):
        try:
            meta_path = f.with_name("metadata.json")
            if (
                meta_path.exists()
                and json.loads(meta_path.read_text()).get("status") != "complete"
            ):
                logger.warning("Skipping incomplete run %s", f.parent)
                continue
            df = pd.read_parquet(f, engine="pyarrow")
            df["run_id"] = f.parent.name
            frames.append(df)
        except Exception as exc:
            logger.warning("Couldn't read %s: %s", f, exc)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
