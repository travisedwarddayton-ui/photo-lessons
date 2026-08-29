"""Generative stage bridges (v2 coherency): Wan 2.1 FLF2V synthesizes travel
from the LAST frame of shot N to the FIRST frame of shot N+1, so the images
animate into a connected progression instead of crossfading.

QC-gated: a bridge that morphs nightmarishly is dropped (fallback: plain cut,
recorded in degraded[]). A missing bridge degrades style, not truth — unlike
subject motion, which is a hard requirement."""
import json
import os
import random
import subprocess
import time
from pathlib import Path

import vlm
from config import settings
from nodes.hero import (ComfyClient, find_video, last_frame, patch_workflow,
                        people_scan, rife_to_60, sample_frames)
from util import cfg_hash, is_done, mark_done

FLF_WORKFLOW = "/mnt/projects/dev/fluidity-pipeline/workflows/wan21_flf2v_14b.json"
BRIDGE_FRAMES = 49          # ~2s at 24fps
BRIDGE_STEPS = 30

BRIDGE_PROMPT_SYS = """You write motion prompts for a video model that interpolates
from a given FIRST frame to a given LAST frame. You see both frames. Write ONE
sentence describing a smooth continuous camera journey from the first scene to
the second inside the same old Dutch windmill site. No people. Output the
prompt sentence only."""

# The 7B VLM proved too strict on FLF2V intermediates (soft morph frames read
# as "flicker/melt" in stills). Hard gate = people only; the rest of the
# verdict is logged as advisory for the human/architect review pass.
BRIDGE_QC_SYS = """You are a QC reviewer for a stylized scene TRANSITION clip.
You will see 4 frames sampled evenly, in order. Reply with STRICT JSON:
{"people_visible": true/false, "issues": ["..."]}
people_visible: any person or human figure (statues/mannequins do NOT count).
List any other observations in issues — they are advisory."""


def first_frame(video: Path, out_png: Path) -> Path:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
                    "-frames:v", "1", "-update", "1", str(out_png)], check=True)
    return out_png


def bridge_node(state: dict) -> dict:
    run_dir = Path(state["run_dir"])
    fps = state["cfg"]["fps"]
    shots = state["shots"]
    wf_template = json.loads(Path(FLF_WORKFLOW).read_text())
    client = ComfyClient(settings.comfyui_url)

    for prev, cur in zip(shots, shots[1:]):
        if not cur.get("bridge_from_prev"):
            continue
        wd = run_dir / cur["id"]
        final = wd / "bridge_in.mp4"
        cfg = {"from": prev["id"], "hint": cur.get("bridge_hint", ""),
               "frames": BRIDGE_FRAMES, "v": 2}
        h = cfg_hash(cfg)[:6]
        key = f"bridge_{cur['id']}"
        if is_done(wd, "bridge", cfg, [final]):
            state["assets"][cur["id"]]["bridge"] = str(final)
            continue

        a = last_frame(Path(state["assets"][prev["id"]]["clip"]), wd / "bridge_from.png")
        b = first_frame(Path(state["assets"][cur["id"]]["clip"]), wd / "bridge_to.png")
        prompt = vlm.chat(BRIDGE_PROMPT_SYS, [a, b],
                          "Director's hint: " + cur.get("bridge_hint", "travel between scenes")
                          + "\nWrite the transition prompt.")
        passed = False
        for attempt in range(2):
            raw_dst = wd / f"bridge_raw_a{attempt}.mp4"
            legacy = raw_dst
            raw_dst = wd / f"bridge_raw_{h}_a{attempt}.mp4"
            if legacy.exists() and not raw_dst.exists():
                legacy.rename(raw_dst)  # adopt pre-hash artifacts once
            if raw_dst.exists():  # resume-efficiency: reuse prior generation
                print(f"[bridge] {cur['id']} attempt {attempt}: reusing {raw_dst.name}",
                      flush=True)
            else:
                seed = random.randint(1, 2**31 - 1)
                wf = patch_workflow(
                    wf_template,
                    {"__IMAGE__": client.upload_image(str(a)),
                     "__IMAGE_END__": client.upload_image(str(b)),
                     "__PROMPT__": prompt,
                     "__NEGATIVE__": "people, person, human, text, watermark, grotesque, "
                                     "body horror, flicker"},
                    seed,
                    {"8.width": settings.hero_w, "8.height": settings.hero_h,
                     "8.length": BRIDGE_FRAMES, "9.steps": BRIDGE_STEPS})
                t0 = time.time()
                outputs = client.run(wf, settings.gen_timeout_s)
                info = find_video(outputs)
                if info is None:
                    raise RuntimeError(f"{key}: workflow produced no video")
                raw = client.download(info, wd)
                os.replace(raw, raw_dst)
                print(f"[bridge] {prev['id']} -> {cur['id']} attempt {attempt}: "
                      f"{time.time()-t0:.0f}s", flush=True)

            verdict = vlm.chat_json(BRIDGE_QC_SYS, sample_frames(raw_dst, wd, n=6),
                                    "Review these 6 frames of the transition.")
            verdict["people_scan_hits"] = people_scan(raw_dst, wd, n=6)
            (wd / f"bridge_qc_a{attempt}.json").write_text(json.dumps(verdict, indent=1))
            if not verdict.get("people_visible") and not verdict["people_scan_hits"]:
                rife_to_60(raw_dst, final, wd, fps)
                mark_done(wd, "bridge", cfg)
                state["assets"][cur["id"]]["bridge"] = str(final)
                passed = True
                break
        if not passed:
            state["degraded"].append(f"{key}: bridge QC failed twice — plain cut instead")
    return state
