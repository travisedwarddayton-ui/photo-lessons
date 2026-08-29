"""2.5D depth-parallax renderer. Every shot becomes a real camera move —
depth-modulated dolly/pan/orbit rendered frame-by-frame with torch grid_sample.
No stills: a zoom component is always present.
"""
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from config import settings
from util import is_done, mark_done

OVERSCAN = 1.15


def _ease(t: np.ndarray) -> np.ndarray:
    return 3 * t**2 - 2 * t**3


def _camera_path(move: str, n: int):
    """Per-frame (pan_x_px, pan_y_px, zoom). Zoom never identity-flat."""
    t = np.linspace(0.0, 1.0, n)
    e = _ease(t)
    amp, zamp = settings.parallax_amp_px, settings.zoom_amp
    zero = np.zeros(n)
    if move == "push_in":
        return zero, zero, 1.0 + zamp * e
    if move == "pull_back":
        return zero, zero, 1.0 + zamp * (1 - e)
    if move in ("lateral_l", "lateral_r"):
        s = -1 if move.endswith("_l") else 1
        return s * amp * (2 * e - 1), zero, 1.02 + 0.04 * e
    if move in ("orbit_l", "orbit_r"):
        s = -1 if move.endswith("_l") else 1
        return (s * amp * (2 * e - 1),
                amp * 0.35 * np.sin(np.pi * e),
                1.0 + 0.05 * e)
    if move == "rise":
        return zero, -amp * (2 * e - 1), 1.0 + 0.05 * e
    raise ValueError(f"unknown move {move!r}")


def _crop_box(iw: int, ih: int, aspect: float, anchor: float = 0.5):
    """Largest window of `aspect` (w/h) inside iw x ih, horizontally anchored."""
    ch = ih
    cw = int(round(ch * aspect))
    if cw > iw:
        cw = iw
        ch = int(round(cw / aspect))
    x0 = int(round((iw - cw) * anchor))
    y0 = (ih - ch) // 2
    return x0, y0, cw, ch


def render_clip(main: Path, depth_npy: Path, out_mp4: Path, move: str,
                seconds: float, fps: int, anchor: float = 0.5) -> None:
    ow, oh = settings.out_w, settings.out_h
    rw, rh = int(round(ow * OVERSCAN)) // 2 * 2, int(round(oh * OVERSCAN)) // 2 * 2
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    img = cv2.cvtColor(cv2.imread(str(main)), cv2.COLOR_BGR2RGB)
    dep = np.load(depth_npy)

    x0, y0, cw, ch = _crop_box(img.shape[1], img.shape[0], rw / rh, anchor)
    img_c = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (rw, rh), interpolation=cv2.INTER_AREA)
    dh, dw = dep.shape
    sx, sy = dw / img.shape[1], dh / img.shape[0]
    dep_c = dep[int(y0 * sy):int((y0 + ch) * sy), int(x0 * sx):int((x0 + cw) * sx)]
    dep_c = cv2.resize(dep_c, (rw, rh), interpolation=cv2.INTER_LINEAR)
    dep_c = cv2.GaussianBlur(dep_c, (13, 13), 0)

    timg = torch.from_numpy(img_c).float().permute(2, 0, 1)[None].to(dev) / 255.0
    tdep = torch.from_numpy(dep_c).float()[None, None].to(dev)

    ys, xs = torch.meshgrid(torch.arange(rh, device=dev, dtype=torch.float32),
                            torch.arange(rw, device=dev, dtype=torch.float32),
                            indexing="ij")
    cx, cy = (rw - 1) / 2.0, (rh - 1) / 2.0
    fp = settings.focal_plane
    d = tdep[0, 0]

    n = max(int(round(seconds * fps)), fps)
    pan_x, pan_y, zoom = _camera_path(move, n)

    mx, my = (rw - ow) // 2, (rh - oh) // 2
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{ow}x{oh}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", "17",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE)
    try:
        with torch.no_grad():
            for i in range(n):
                z = float(zoom[i])
                zp = 1.0 + (z - 1.0) * (0.55 + 0.9 * d)   # nearer pixels zoom more
                sxp = cx + (xs - cx) / zp - (float(pan_x[i]) * (d - fp) + float(pan_x[i]) * 0.25)
                syp = cy + (ys - cy) / zp - (float(pan_y[i]) * (d - fp) + float(pan_y[i]) * 0.25)
                grid = torch.stack((sxp / (rw - 1) * 2 - 1, syp / (rh - 1) * 2 - 1), dim=-1)[None]
                warped = torch.nn.functional.grid_sample(
                    timg, grid, mode="bilinear", padding_mode="reflection", align_corners=True)
                frame = warped[0, :, my:my + oh, mx:mx + ow]
                frame8 = (frame.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
                enc.stdin.write(np.ascontiguousarray(frame8).tobytes())
    finally:
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError(f"ffmpeg encode failed for {out_mp4}")


def parallax_node(state: dict) -> dict:
    run_dir = Path(state["run_dir"])
    fps = state["cfg"]["fps"]
    for shot in state["shots"]:
        wd = run_dir / shot["id"]
        out = wd / "clip_parallax.mp4"
        cfg = {"move": shot["move"], "sec": round(shot["render_seconds"], 2), "fps": fps,
               "amp": settings.parallax_amp_px, "zoom": settings.zoom_amp,
               "fp": settings.focal_plane, "os": OVERSCAN, "v": 1}
        if not is_done(wd, "parallax", cfg, [out]):
            render_clip(wd / "main.jpg", wd / "depth.npy", out, shot["move"],
                        shot["render_seconds"], fps, float(shot.get("crop_anchor", 0.5)))
            mark_done(wd, "parallax", cfg)
        state["assets"][shot["id"]]["clip"] = str(out)
        state["assets"][shot["id"]]["clip_kind"] = "parallax"
    torch.cuda.empty_cache()
    return state
