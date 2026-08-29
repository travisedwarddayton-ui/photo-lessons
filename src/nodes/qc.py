"""Episode-level QC gate over EVERY clip (parallax and hero alike).
Two independent checks, both hard requirements of the brief:
  1. motion: mean absolute frame difference must exceed threshold (no stills);
  2. content: Qwen2.5-VL rubric — no people, no broken warps.
VLM unreachable => HALT (fail-closed). A clip failing => halt with report;
the graph does not silently assemble around a bad clip.
"""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

import vlm
from util import ffprobe_duration

CLIP_QC_SYS = """You are a strict QC reviewer for short video clips built from real
photographs. You will see 4 frames sampled evenly from one clip, in order.
Reply with STRICT JSON:
{"people_visible": true/false, "broken_geometry": true/false, "issues": ["..."]}
people_visible: any recognizable person or human figure (statues, mannequins and
puppets do NOT count). broken_geometry: severe smearing, tearing or unnatural
bending of straight structures (mild edge softness near borders is fine)."""

MOTION_THRESHOLD = 2.0  # mean abs luma diff (0-255) between spaced frames


def _motion_score(clip: Path) -> float:
    dur = ffprobe_duration(clip)
    frames = []
    for t in (dur * 0.1, dur * 0.5, dur * 0.9):
        out = clip.parent / f"_m_{t:.1f}.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}",
                        "-i", str(clip), "-frames:v", "1", str(out)], check=True)
        frames.append(cv2.imread(str(out), cv2.IMREAD_GRAYSCALE).astype(np.float32))
        out.unlink()
    return float(np.mean([np.abs(frames[i + 1] - frames[i]).mean()
                          for i in range(len(frames) - 1)]))


def qc_node(state: dict) -> dict:
    from nodes.hero import sample_frames as _sample_frames  # shared frame sampler
    run_dir = Path(state["run_dir"])
    failures = []
    for shot in state["shots"]:
        asset = state["assets"][shot["id"]]
        clip = Path(asset["clip"])
        wd = run_dir / shot["id"]

        score = _motion_score(clip)
        asset["motion_score"] = score
        if score < MOTION_THRESHOLD:
            failures.append(f"{shot['id']}: STATIC (motion {score:.2f} < {MOTION_THRESHOLD})")
            continue

        verdict = vlm.chat_json(CLIP_QC_SYS, _sample_frames(clip, wd), "Review these 4 frames.")
        (wd / "clip_qc.json").write_text(json.dumps(verdict, indent=1))
        asset["qc"] = verdict
        if verdict.get("people_visible"):
            failures.append(f"{shot['id']}: person visible in clip")
        if verdict.get("broken_geometry"):
            failures.append(f"{shot['id']}: broken geometry {verdict.get('issues')}")

    if failures:
        raise SystemExit("QC gate failed:\n  " + "\n  ".join(failures))
    return state
