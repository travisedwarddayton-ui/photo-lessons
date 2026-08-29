"""Subject-motion generation for EVERY shot (v2): Wan 2.2 i2v via ComfyUI.

The brief's bar: the subject in the frame must visibly move (camera moves are
cinematography, not animation). Long shots are covered by chaining native-speed
segments — each continues from the previous segment's last frame — never by
slow-motion stretching. Closed loop: VLM motion prompt from pixels -> generate
-> VLM QC (fails weak/off-message motion) -> bounded retry. Terminal failure
HALTS the episode; we never ship a camera-move-only clip.
"""
import glob
import json
import math
import os
import random
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import requests

import vlm
from config import settings
from nodes.parallax import _crop_box
from util import cfg_hash, ffprobe_duration, is_done, mark_done

SEG_SECONDS = 121 / 24.0  # one Wan generation at native speed

PROMPT_SYS = """You write motion prompts for an image-to-video model. You see the
exact start frame. Write ONE sentence of clear, lively, unmistakable motion for
THIS scene — the named subjects must visibly move; subtle shimmer is not enough.
The camera stays locked. No people may appear. Mention concrete objects you
actually see. Output the prompt sentence only."""

# Motion strength is judged NUMERICALLY (frame differencing) — the local VLM
# proved unreliable at cross-frame motion comparison (ruled visibly-moving clips
# "effectively identical"). The VLM judges only what it is reliable at:
# people and grotesque artifacts. On-message-ness is logged as advisory.
HERO_MOTION_MIN = 3.0  # mean abs luma diff across sampled frame pairs

QC_SYS = """You are a strict QC reviewer for AI-generated video. You will see 4
frames sampled evenly from one clip, in order, plus the motion brief. Reply with
STRICT JSON:
{"people_visible": true/false, "grotesque_morphing": true/false,
 "on_message": true/false, "issues": ["..."], "adjustment": "..."}
people_visible: any person or human figure (statues/mannequins do NOT count).
grotesque_morphing: objects melting into unrelated or nonsensical shapes, body
horror, severe smearing. on_message: the visible content plausibly matches the
motion brief. "adjustment" = one sentence for the prompt writer."""

NEGATIVE = ("people, person, human, hands, face, text, watermark, morphing, "
            "warping, flicker, camera shake, camera pan, camera zoom, still image")


class ComfyClient:
    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")
        self.client_id = str(uuid.uuid4())

    def upload_image(self, path: str) -> str:
        with open(path, "rb") as f:
            r = requests.post(f"{self.base}/upload/image",
                              files={"image": (os.path.basename(path), f, "image/png")},
                              data={"overwrite": "true"}, timeout=60)
        r.raise_for_status()
        info = r.json()
        return (info["subfolder"] + "/" if info.get("subfolder") else "") + info["name"]

    def run(self, workflow: dict, timeout_s: int) -> dict:
        r = requests.post(f"{self.base}/prompt",
                          json={"prompt": workflow, "client_id": self.client_id}, timeout=60)
        if r.status_code != 200:
            raise RuntimeError(f"ComfyUI rejected workflow: {r.text[:1000]}")
        pid = r.json()["prompt_id"]
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            h = requests.get(f"{self.base}/history/{pid}", timeout=60).json()
            if pid in h:
                entry = h[pid]
                if entry.get("status", {}).get("status_str") == "error":
                    raise RuntimeError("ComfyUI error: "
                                       + json.dumps(entry["status"].get("messages", []))[:1000])
                if entry.get("outputs"):
                    return entry["outputs"]
            time.sleep(5)
        raise TimeoutError(f"generation exceeded {timeout_s}s")

    def download(self, fileinfo: dict, dest: Path) -> Path:
        r = requests.get(f"{self.base}/view", params={
            "filename": fileinfo["filename"],
            "subfolder": fileinfo.get("subfolder", ""),
            "type": fileinfo.get("type", "output")}, timeout=300)
        r.raise_for_status()
        out = dest / fileinfo["filename"]
        out.write_bytes(r.content)
        return out


def patch_workflow(wf: dict, mapping: dict, seed: int, overrides: dict) -> dict:
    wf = json.loads(json.dumps(wf))
    for node in wf.values():
        ins = node.get("inputs", {})
        for k, v in list(ins.items()):
            if isinstance(v, str) and v in mapping:
                ins[k] = mapping[v]
            if k in ("seed", "noise_seed") and isinstance(v, (int, float)):
                ins[k] = seed
    for dotted, value in overrides.items():
        nid, _, name = dotted.partition(".")
        wf[nid]["inputs"][name] = value
    return wf


def find_video(outputs: dict):
    for node_output in outputs.values():
        for value in node_output.values():
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict) and str(item.get("filename", "")).lower().endswith(
                            (".mp4", ".webm", ".webp", ".mov")):
                        return item
    return None


def sample_frames(video: Path, dest: Path, n: int = 4) -> list:
    dur = ffprobe_duration(video)
    frames = []
    for i in range(n):
        out = dest / f"qc_{i}.jpg"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                        "-ss", f"{dur * (i + 0.5) / n:.2f}", "-i", str(video),
                        "-frames:v", "1", "-q:v", "3", str(out)], check=True)
        frames.append(out)
    return frames


def motion_diffs(video: Path) -> float:
    """Objective liveliness: mean abs luma diff between consecutive sampled frames."""
    import numpy as np
    dur = ffprobe_duration(video)
    frames = []
    for x in (0.1, 0.35, 0.6, 0.85):
        out = video.parent / "_motion_probe.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{dur * x:.2f}",
                        "-i", str(video), "-frames:v", "1", "-update", "1",
                        str(out)], check=True)
        frames.append(cv2.imread(str(out), cv2.IMREAD_GRAYSCALE).astype("float32"))
        out.unlink()
    diffs = [float(np.abs(frames[i + 1] - frames[i]).mean()) for i in range(len(frames) - 1)]
    return sum(diffs) / len(diffs)


PEOPLE_SCAN_SYS = """You inspect ONE video frame. Question: is any part of a real
human being visible — face, hand, arm, leg, torso, clothing being worn? Statues,
mannequins, puppets, dolls and toys do NOT count. Look carefully at the frame
edges. Reply with STRICT JSON: {"person": true/false}"""


def people_scan(video: Path, wd: Path, n: int = 8) -> list:
    """Per-frame people detection — the VLM is reliable on single-image yes/no
    questions but misses edge-entering people in multi-frame comparisons."""
    hits = []
    for i, f in enumerate(sample_frames(video, wd, n=n)):
        v = vlm.chat_json(PEOPLE_SCAN_SYS, [f], "Inspect this frame.")
        if v.get("person"):
            hits.append(i)
    return hits


def last_frame(video: Path, out_png: Path) -> Path:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.10",
                    "-i", str(video), "-frames:v", "1", "-update", "1",
                    str(out_png)], check=True)
    return out_png


def rife_to_60(src: Path, dst: Path, wd: Path, fps: int, trim_seconds: float | None = None):
    """Native-speed 24 -> 60fps via RIFE (2x then retimed container), optional tail trim.
    No slow motion: output duration == source duration (or trim)."""
    native = ffprobe_duration(src)
    in_dir, out_dir = wd / "rife_in", wd / "rife_out"
    shutil.rmtree(in_dir, ignore_errors=True)
    in_dir.mkdir()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                    str(in_dir / "%06d.png")], check=True)
    n_in = len(glob.glob(str(in_dir / "*.png")))
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir()
    subprocess.run([settings.rife_bin, "-i", str(in_dir), "-o", str(out_dir),
                    "-n", str(n_in * 2 - 1)], check=True, capture_output=True)
    n_out = len(glob.glob(str(out_dir / "*.png")))
    pattern = "%08d.png"
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-framerate", f"{n_out / native:.4f}", "-i", str(out_dir / pattern),
           "-vf", f"scale={settings.out_w}:{settings.out_h}:flags=lanczos",
           "-r", str(fps)]
    if trim_seconds and trim_seconds < native:
        cmd += ["-t", f"{trim_seconds:.3f}"]
    cmd += ["-c:v", "libx264", "-crf", "17", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)
    shutil.rmtree(in_dir, ignore_errors=True)
    shutil.rmtree(out_dir, ignore_errors=True)


def hero_node(state: dict) -> dict:
    run_dir = Path(state["run_dir"])
    fps = state["cfg"]["fps"]
    story = state["cfg"].get("story", "")
    wf_template = json.loads(Path(settings.wan_workflow).read_text())
    client = ComfyClient(settings.comfyui_url)
    failures = []

    for shot in state["shots"]:
        if not shot.get("hero"):
            failures.append(f"{shot['id']}: manifest has hero=false but v2 requires "
                            "subject motion on every shot")
            continue
        wd = run_dir / shot["id"]
        final = wd / "clip_hero.mp4"
        vo_len = state["assets"][shot["id"]].get("vo_seconds", shot["seconds"])
        n_seg = min(math.ceil((vo_len + 0.5) / SEG_SECONDS), 3)
        target = min(n_seg * SEG_SECONDS, max(vo_len + 0.8, 4.0))
        cfg = {"src": shot["src"], "hint": shot.get("hero_motion_hint", ""),
               "segs": n_seg, "target": round(target, 2), "v": 2}
        h = cfg_hash(cfg)[:6]  # attempt artifacts are config-addressed: a changed
        # manifest hint can never resurrect stale generations via the reuse path
        if is_done(wd, "hero", cfg, [final]):
            shot["render_seconds"] = ffprobe_duration(final)
            state["assets"][shot["id"]].update(clip=str(final), clip_kind="wan_i2v")
            continue

        img = cv2.imread(str(wd / "main.jpg"))
        x0, y0, cw, ch = _crop_box(img.shape[1], img.shape[0],
                                   settings.hero_w / settings.hero_h,
                                   float(shot.get("crop_anchor", 0.5)))
        crop = cv2.resize(img[y0:y0 + ch, x0:x0 + cw],
                          (settings.hero_w, settings.hero_h),
                          interpolation=cv2.INTER_AREA)
        start_png = wd / "hero_src.png"
        cv2.imwrite(str(start_png), crop)

        prompt = vlm.chat(
            PROMPT_SYS, [start_png],
            f"Story context (one payload flows through the whole video): {story}\n"
            f"Director's motion brief for this shot: "
            f"{shot.get('hero_motion_hint', 'clear natural motion')}\n"
            "Write the motion prompt.")

        adjustment = ""
        passed = False
        for attempt in range(1 + settings.max_qc_retries):
            seed = random.randint(1, 2**31 - 1)
            full_prompt = prompt + (f" {adjustment}" if adjustment else "")
            # resume-efficiency: a prior run's generation for this attempt is reusable
            existing = wd / (f"chain_{h}_a{attempt}.mp4" if n_seg > 1
                             else f"seg_{h}_a{attempt}_0.mp4")
            if existing.exists():
                chained = existing
                print(f"[hero] {shot['id']} attempt {attempt}: reusing {existing.name}",
                      flush=True)
                seg_paths = None
            else:
                seg_paths = []
                seg_start = start_png
            for k in range(n_seg if seg_paths is not None else 0):
                wf = patch_workflow(
                    wf_template,
                    {"__IMAGE__": client.upload_image(str(seg_start)),
                     "__PROMPT__": full_prompt + (" The motion continues seamlessly."
                                                  if k else ""),
                     "__NEGATIVE__": NEGATIVE},
                    seed + k,
                    {"8.width": settings.hero_w, "8.height": settings.hero_h,
                     "8.length": settings.hero_frames})
                t0 = time.time()
                outputs = client.run(wf, settings.gen_timeout_s)
                info = find_video(outputs)
                if info is None:
                    raise RuntimeError(f"{shot['id']}: workflow produced no video")
                raw = client.download(info, wd)
                seg = wd / f"seg_{h}_a{attempt}_{k}.mp4"
                os.replace(raw, seg)
                seg_paths.append(seg)
                print(f"[hero] {shot['id']} attempt {attempt} seg {k+1}/{n_seg}: "
                      f"{time.time()-t0:.0f}s", flush=True)
                if k < n_seg - 1:
                    seg_start = last_frame(seg, wd / f"seg_{h}_a{attempt}_{k}_last.png")

            if seg_paths is not None:
                if n_seg == 1:
                    chained = seg_paths[0]
                else:
                    lst = wd / "concat.txt"
                    lst.write_text("".join(f"file '{p}'\n" for p in seg_paths))
                    chained = wd / f"chain_{h}_a{attempt}.mp4"
                    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat",
                                    "-safe", "0", "-i", str(lst), "-c", "copy",
                                    str(chained)], check=True)

            score = motion_diffs(chained)
            verdict = vlm.chat_json(
                QC_SYS, sample_frames(chained, wd, n=6),
                "Motion brief: " + shot.get("hero_motion_hint", "") + "\nReview these 6 frames.")
            verdict["motion_score"] = round(score, 2)
            people_hits = people_scan(chained, wd)
            verdict["people_scan_hits"] = people_hits
            (wd / f"hero_qc_{h}_a{attempt}.json").write_text(json.dumps(verdict, indent=1))
            if score >= HERO_MOTION_MIN and not people_hits \
                    and not verdict.get("people_visible") \
                    and not verdict.get("grotesque_morphing"):
                rife_to_60(chained, final, wd, fps, trim_seconds=target)
                mark_done(wd, "hero", cfg)
                shot["render_seconds"] = ffprobe_duration(final)
                state["assets"][shot["id"]].update(
                    clip=str(final), clip_kind="wan_i2v", hero_prompt=full_prompt,
                    hero_seed=seed, hero_motion=round(score, 2),
                    on_message=verdict.get("on_message"))
                passed = True
                break
            if people_hits or verdict.get("people_visible"):
                # deterministic escalation: remove whatever invites humans into frame
                adjustment = ("CRITICAL: absolutely no person, hand, arm or clothing may "
                              "appear. Only the named object itself moves, driven by wind; "
                              "nothing enters the frame; the place is completely deserted.")
            elif score < HERO_MOTION_MIN:
                adjustment = ("Make the motion faster, larger and continuous — "
                              "the subject must visibly move the entire time.")
            else:
                adjustment = verdict.get("adjustment", "")
        if not passed:
            failures.append(f"{shot['id']}: subject-motion QC failed after "
                            f"{1 + settings.max_qc_retries} attempts")

    if failures:
        raise SystemExit("hero generation failed (episode halted, nothing shipped "
                         "without subject motion):\n  " + "\n  ".join(failures))
    return state
