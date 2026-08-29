"""Depth maps via Depth-Anything-V2-Small. Loaded once, freed after (VRAM sequencing)."""
from pathlib import Path

import numpy as np
from PIL import Image

from config import settings
from util import is_done, mark_done

MAX_SIDE = 1554  # multiple of 14 (ViT patch), plenty for warping


def depth_node(state: dict) -> dict:
    run_dir = Path(state["run_dir"])
    todo = []
    for shot in state["shots"]:
        wd = run_dir / shot["id"]
        out = wd / "depth.npy"
        cfg = {"model": settings.depth_model, "src": shot["src"]}
        state["assets"][shot["id"]]["depth"] = str(out)
        if not is_done(wd, "depth", cfg, [out]):
            todo.append((shot, wd, out, cfg))
    if not todo:
        return state

    import torch
    from transformers import pipeline as hf_pipeline
    pipe = hf_pipeline("depth-estimation", model=settings.depth_model,
                       device=0, torch_dtype=torch.float16)
    for shot, wd, out, cfg in todo:
        img = Image.open(wd / "main.jpg")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        pred = pipe(img)["predicted_depth"].float().cpu().numpy()
        if pred.ndim == 3:
            pred = pred[0]
        # DA-V2 emits disparity-like values: larger = nearer. Normalize 0..1 (1 = near).
        lo, hi = np.percentile(pred, 1), np.percentile(pred, 99)
        d = np.clip((pred - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
        np.save(out, d)
        Image.fromarray((d * 255).astype(np.uint8)).save(wd / "depth.png")
        mark_done(wd, "depth", cfg)

    del pipe
    torch.cuda.empty_cache()
    return state
