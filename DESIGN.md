# photo-lessons — engine design (code-level)

**Machine, not artifact:** a general LangGraph that turns (episode manifest + spatial photos)
into a fully-animated teaching video. ETL episode is input #1, not the product.
Domain specifics (concept, script, shot list) live in `episodes/*.yaml` DATA — zero
concept-specific logic in code.

**Hard rules honored:** idempotent nodes (content-addressed per-shot workdirs, skip-if-done),
LangGraph-first, modular (each node importable + CLI-runnable), no simulations (every frame
rendered from Travis's pixels), fail-closed (missing VLM/TTS ⇒ explicit `degraded` flags in
state, never silent fakes), VRAM-sequenced (depth model unloaded before Wan runs).

## Topology

```
load_manifest ─► ingest ─► depth ─► parallax ─► hero_i2v ─► qc_clips ─► overlay ─► vo ─► captions ─► assemble ─► verify
                                              (subset)       │
                                                   ▲─────────┘ fail: bounded retry (amplitude/seed adjust, MAX_QC_RETRIES=2)
```

Sequential graph, per-shot fan-out INSIDE nodes (map over shots) so state stays a single
JSON-serializable dict; every node writes its outputs under `runs/<episode>/<shot_id>/`
and records paths in state. Resume = rerun graph; nodes skip work whose output file exists
with matching config hash.

## State (TypedDict, all JSON-serializable)

```python
class Shot(TypedDict):
    id: str            # "s01_hook"
    src: str           # absolute HEIC path
    stage: str         # extract|transform|load|hook|kicker  (overlay label key)
    move: str          # push_in|pull_back|orbit_l|orbit_r|lateral_l|lateral_r|rise
    seconds: float
    hero: bool         # True ⇒ Wan i2v attempt, parallax remains fallback
    vo: str            # narration text for this shot
    caption: str       # burned caption text
class EpState(TypedDict):
    episode: str; cfg: dict          # manifest dump
    shots: list[Shot]
    assets: dict[str, dict]          # shot_id -> {main, depth, clip, qc, ...}
    degraded: list[str]              # honest failure notes
    final: str | None
```

## Nodes (contracts)

1. **load_manifest** `episodes/etl.yaml` → shots. Validates src files exist; people
   blacklist respected (manifest cannot reference blacklisted files).
2. **ingest** — `heif-convert` HEIC → `main.jpg` (5712×4284) + stereo `sl.jpg`,`sr.jpg`.
   EXIF row from spatial csv copied to `meta.json`. Idempotent: skip if main.jpg exists.
3. **depth** — Depth-Anything-V2-Small (transformers, fp16, GPU) on main.jpg →
   `depth.npy` (float32 0..1, far=0) + `depth.png` preview. Model loaded once for all
   shots, then **explicitly freed (del + cuda.empty_cache)** before hero_i2v.
   Stereo pair kept on disk for future true-stereo upgrade (noted, not used v1).
4. **parallax** — pure torch, no external deps: layered depth-warp.
   - Crop main to 9:16 window (manifest per-shot `crop_anchor`, default center).
   - Target 1080×1920@60fps, `seconds`*60 frames.
   - Camera path: parametric ease-in-out (smoothstep) on (tx,ty,tz,rot) per `move`;
     amplitude `PARALLAX_AMP` (default 28px max shift at 1080p — conservative, no tearing).
   - Warp: inverse mapping via `grid_sample`; disocclusion filled by 5-tap depth-dilated
     edge stretch (standard 2.5D practice, invisible at this amplitude).
   - Ken-Burns zoom component (4–7%) ALWAYS present ⇒ literally zero static frames.
   - Output `clip_parallax.mp4` (h264, crf 17). ~2s/shot on 4090 — cheap.
5. **hero_i2v** — for `hero: true` shots only. Reuses fluidity-pipeline PATTERN inline
   (not import — its graph is single-image single-run):
   a. prompt-from-pixels: POST frame to Qwen2.5-VL :8095 → motion prompt (camera locked,
      subject motion only: "gears rotate slowly", "water flows").
   b. ComfyUI :8188 `/prompt` with `workflows/wan22_ti2v_5b.json` patched (image, prompt,
      seed, 121 frames @24fps ≈5s, 704×1280 → upscale to 1080×1920 lanczos).
   c. poll `/history`, fetch webp/mp4 output.
   d. QC (see 6). Fail ⇒ retry ≤2 with VLM adjustment + new seed. Final fail ⇒ parallax
      fallback + degraded note. RIFE 24→60fps via fluidity-tools rife.sh (png seq roundtrip).
6. **qc_clips** — per clip: sample 4 frames → Qwen2.5-VL rubric JSON
   {people_visible, warp_artifacts, morphing, static, verdict}. `people_visible` on any
   non-manifest person, or `static` ⇒ HARD FAIL (aims: no people, no stills).
   VLM down ⇒ pipeline HALTS (fail-closed, no auto-pass) with degraded note.
7. **overlay** — PIL frame sequences (RGBA, 60fps) composited by ffmpeg `overlay`:
   - stage chip (glass tile: rounded rect, 60% black, 1px white/20 border, backdrop shade)
     slides in at t=0.4s: `EXTRACT` / `TRANSFORM` / `LOAD` (+ hook/kicker variants).
   - mini-DAG (3 nodes E→T→L, bottom): current stage node lit (fill pulse 0.9→0.6 alpha),
     done nodes solid, future nodes hollow.
   Fonts: DejaVuSans-Bold (on box). Pure data-driven from shot.stage.
8. **vo** — Kokoro-82M TTS (af_heart voice) per shot text → `vo.wav`; measured duration
   feeds assemble (clip stretched? NO — clips sized ≥ vo; pad with tail freeze NEVER —
   instead parallax `seconds` = vo_duration + 0.4 pre-measured: vo runs BEFORE parallax
   in final ordering? → v1 compromise: manifest seconds authored ≥ spoken length; assemble
   trims audio-video to max(vo, clip) with video always moving (loop-free, clips authored longer).
   Install fail ⇒ degraded: captions-only episode, stated in report.
   ORDERING FIX: graph order is actually load→ingest→depth→vo→parallax→hero→qc→overlay→captions→assemble;
   vo before parallax so每 shot duration = vo_duration+0.5s exactly. (Diagram above simplified.)
9. **captions** — ASS subtitles (libass), 2-line max, keyword emphasis color #FFD166,
   positioned above mini-DAG; burned in assemble pass.
10. **assemble** — ffmpeg: concat clips with 0.25s xfade, overlay chips+DAG, mix VO track
    (+ -14 LUFS loudnorm), burn ASS, faststart. → `runs/etl/final/etl_ep1_9x16.mp4`.
11. **verify** — ffprobe duration/fps/streams; motion check: sampled frame-diff per shot
    (mean abs diff > threshold ⇒ animated, else FAIL "still detected"); writes REPORT.md.

## Config / env
`.env`: COMFYUI_URL=127.0.0.1:8188, VLM_BASE_URL=127.0.0.1:8095/v1, RIFE_BIN=…/rife.sh,
PARALLAX_AMP, MAX_QC_RETRIES=2. Aspect 9:16 v1 (funnel/channel decision still open).

## VRAM sequence
DA-V2-small (~0.6GB) → freed → Kokoro (CPU) → Wan 2.2 5B via ComfyUI (needs card; ComfyUI
frees after) → RIFE (vulkan, small). llama.cpp VLM already resident (CPU/partial). No
concurrent heavy jobs; single graph process; check nvidia-smi before hero_i2v launch.

## v2 (2026-07-05, after Travis feedback)

Camera moves are NOT animation. Standing rule (memory:
feedback-animation-means-subject-motion): every shot's SUBJECT must visibly
move, on-message, and stages must animate into one coherent progression.

- **hero path is the only path**: Wan 2.2 i2v for all shots; parallax node kept
  as a library, unwired. Terminal QC failure HALTS (never ship camera-move-only).
- **native-speed chaining**: long shots = up to 3 chained 5s segments (each
  continues from the previous last frame); tail-trimmed to VO+0.8s; RIFE 24→60
  at native speed (no slow-motion).
- **QC bar raised**: VLM rubric gains subject_motion_strong (fail if the briefed
  subject isn't clearly moving); episode qc MOTION_THRESHOLD 1.0→2.0.
- **coherency**: single-location storyline (fountain cut; grain→flour→product
  payload woven into every motion prompt via manifest `story`); adjacent shots
  joined by Wan 2.1 FLF2V bridges (nodes/bridge.py — last frame of N → first
  frame of N+1, 49f @ 20 steps, VLM QC, fallback plain cut, degraded note).
- **graph v2**: manifest → ingest → vo → hero → bridge → qc → overlay (now with
  fade-out before cuts) → assemble (hard-cut concat of [shot, bridge, …], no
  xfade) → verify.

## Validation (N>1 by construction)
Engine knows nothing about ETL. Second manifest (`episodes/catalog.yaml`, museum-vitrine
metadata lesson) compiles from the same photo pool later — proves generality.
