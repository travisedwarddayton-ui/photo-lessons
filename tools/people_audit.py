"""Retroactive people audit: per-frame VLM scan of every assembled clip/bridge."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from nodes.hero import people_scan  # noqa: E402

RUN = Path(__file__).parent.parent / "runs" / "etl"
targets = sorted(RUN.glob("s*/clip_hero.mp4")) + sorted(RUN.glob("s*/bridge_in.mp4"))
bad = []
for t in targets:
    hits = people_scan(t, t.parent, n=8)
    status = f"PEOPLE at samples {hits}" if hits else "clean"
    print(f"{t.parent.name}/{t.name}: {status}", flush=True)
    if hits:
        bad.append(str(t))
print("\nAUDIT RESULT:", "FAIL " + str(bad) if bad else "ALL CLEAN", flush=True)
