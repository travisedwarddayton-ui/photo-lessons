"""Final verification: real checks on the delivered file + honest REPORT.md."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from util import ffprobe_duration


def _probe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def _moving_at(path: str, t: float, wd: Path) -> float:
    vals = []
    for dt in (0.0, 0.4):
        f = wd / f"_v_{t + dt:.2f}.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t + dt:.2f}",
                        "-i", path, "-frames:v", "1", str(f)], check=True)
        vals.append(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE).astype(np.float32))
        f.unlink()
    return float(np.abs(vals[1] - vals[0]).mean())


def verify_node(state: dict) -> dict:
    final = state["final"]
    run_dir = Path(state["run_dir"])
    info = _probe(final)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = [s for s in info["streams"] if s["codec_type"] == "audio"]
    dur = ffprobe_duration(final)

    checks = {
        "resolution": f'{v["width"]}x{v["height"]}',
        "fps": v.get("avg_frame_rate"),
        "duration_s": round(dur, 2),
        "audio": bool(a),
        "shots": {},
    }
    t = 1.0
    problems = []
    while t < dur - 1:
        m = _moving_at(final, t, run_dir)
        checks["shots"][f"t={t:.0f}s"] = round(m, 2)
        if m < 0.8:
            problems.append(f"low motion at t={t:.0f}s (diff {m:.2f})")
        t += max(dur / 10, 3)

    lines = [f"# {state['cfg']['title']} — render report", "",
             f"final: `{final}`",
             f"resolution {checks['resolution']}, fps {checks['fps']}, "
             f"duration {checks['duration_s']}s, audio={checks['audio']}", "",
             "## per-shot", ""]
    for s in state["shots"]:
        asset = state["assets"][s["id"]]
        lines.append(f"- **{s['id']}** [{s['stage']}] {asset.get('clip_kind')}"
                     f" motion={asset.get('motion_score', 0):.2f}"
                     f" vo={asset.get('vo_seconds', 0):.1f}s")
    lines += ["", "## motion sampling (final file)", ""]
    lines += [f"- {k}: {v_}" for k, v_ in checks["shots"].items()]
    if state["degraded"]:
        lines += ["", "## DEGRADED", ""] + [f"- {d}" for d in state["degraded"]]
    if problems:
        lines += ["", "## PROBLEMS", ""] + [f"- {p}" for p in problems]
    (run_dir / "REPORT.md").write_text("\n".join(lines) + "\n")

    if problems:
        raise SystemExit("verify failed:\n  " + "\n  ".join(problems))
    return state
