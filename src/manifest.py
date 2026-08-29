"""Manifest loading + validation. Fail-closed on missing files or blacklist hits."""
from pathlib import Path

import yaml

from config import settings


def load_manifest(state: dict) -> dict:
    path = settings.episodes_dir / f"{state['episode']}.yaml"
    cfg = yaml.safe_load(path.read_text())
    photo_dir = Path(cfg["photo_dir"])
    blacklist = set(cfg.get("people_blacklist", []))

    errors = []
    shots = []
    for s in cfg["shots"]:
        if s["src"] in blacklist:
            errors.append(f"{s['id']}: {s['src']} is people-blacklisted")
        src = photo_dir / s["src"]
        if not src.exists():
            errors.append(f"{s['id']}: {src} does not exist")
        shots.append({**s, "src": str(src)})
    if errors:
        raise SystemExit("manifest validation failed:\n  " + "\n  ".join(errors))

    only = state.get("only_shots")
    if only:
        shots = [s for s in shots if s["id"] in only]

    run_dir = settings.runs_dir / cfg["episode"]
    run_dir.mkdir(parents=True, exist_ok=True)
    return {"cfg": cfg, "shots": shots, "assets": {s["id"]: {} for s in shots},
            "degraded": [], "run_dir": str(run_dir)}
