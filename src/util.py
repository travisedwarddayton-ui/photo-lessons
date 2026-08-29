import hashlib
import json
import subprocess
from pathlib import Path


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def ffprobe_duration(path: str | Path) -> float:
    out = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
              "-of", "default=noprint_wrappers=1:nokey=1", str(path)])
    return float(out.stdout.strip())


def cfg_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def done_marker(workdir: Path, stage: str, cfg) -> Path:
    return workdir / f".done_{stage}_{cfg_hash(cfg)}"


def is_done(workdir: Path, stage: str, cfg, outputs: list[Path]) -> bool:
    """Idempotency: stage is done iff marker for THIS config exists and outputs exist."""
    return done_marker(workdir, stage, cfg).exists() and all(p.exists() for p in outputs)


def mark_done(workdir: Path, stage: str, cfg) -> None:
    for old in workdir.glob(f".done_{stage}_*"):
        old.unlink()
    done_marker(workdir, stage, cfg).touch()
