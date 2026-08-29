"""HEIC -> main.jpg + stereo pair. Idempotent per shot."""
import csv
import json
import shutil
import subprocess
from pathlib import Path

from util import is_done, mark_done


def ingest_node(state: dict) -> dict:
    run_dir = Path(state["run_dir"])
    csv_path = Path(state["cfg"]["photo_dir"]) / "spatial.csv"
    exif = {}
    for c in Path(state["cfg"]["photo_dir"]).glob("*.csv"):
        with open(c) as f:
            for row in csv.DictReader(f):
                exif[row.get("FileName", "")] = row
        break

    for shot in state["shots"]:
        wd = run_dir / shot["id"]
        wd.mkdir(parents=True, exist_ok=True)
        outs = [wd / "main.jpg", wd / "sl.jpg", wd / "sr.jpg"]
        cfg = {"src": shot["src"]}
        if is_done(wd, "ingest", cfg, outs[:1]):
            state["assets"][shot["id"]]["main"] = str(outs[0])
            continue
        tmp = wd / "conv.jpg"
        subprocess.run(["heif-convert", "-q", "95", shot["src"], str(tmp)],
                       check=True, capture_output=True)
        parts = sorted(wd.glob("conv-*.jpg"))
        if parts:  # multi-image spatial HEIC: [main, stereo L, stereo R]
            names = ["main.jpg", "sl.jpg", "sr.jpg"]
            for p, name in zip(parts, names):
                shutil.move(str(p), wd / name)
            for extra in wd.glob("conv-*.jpg"):
                extra.unlink()
        elif tmp.exists():  # plain single-image HEIC
            shutil.move(str(tmp), wd / "main.jpg")
        else:
            raise RuntimeError(f"{shot['id']}: heif-convert produced nothing")
        row = exif.get(Path(shot["src"]).name)
        if row:
            (wd / "meta.json").write_text(json.dumps(row, indent=1))
        mark_done(wd, "ingest", cfg)
        state["assets"][shot["id"]]["main"] = str(wd / "main.jpg")
    return state
