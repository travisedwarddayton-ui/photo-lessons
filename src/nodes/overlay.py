"""Stage chip + E→T→L mini-DAG, rendered by PIL, composited with timed fade-ins.
Pure function of shot.stage — no concept-specific logic in code (labels come
from the manifest's stage vocabulary)."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config import settings
from util import ffprobe_duration, is_done, mark_done, sh

CHIP_TEXT = {"extract": "EXTRACT", "transform": "TRANSFORM", "load": "LOAD",
             "hook": "E · T · L", "kicker": "E · T · L"}
DAG_ORDER = ["extract", "transform", "load"]
W, H = settings.out_w, settings.out_h


def _glass_tile(text: str, font_size: int = 58, pad_x: int = 46, pad_y: int = 26) -> Image.Image:
    font = ImageFont.truetype(settings.font_bold, font_size)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    x0, y0, x1, y1 = tmp.textbbox((0, 0), text, font=font)
    tw, th = x1 - x0, y1 - y0
    w, h = tw + 2 * pad_x, th + 2 * pad_y
    img = Image.new("RGBA", (w + 24, h + 24), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle((12, 16, 12 + w, 16 + h), 26, fill=(0, 0, 0, 110))
    img = Image.alpha_composite(img, shadow.filter(ImageFilter.GaussianBlur(8)))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((12, 12, 12 + w, 12 + h), 26, fill=(12, 16, 22, 168),
                        outline=(255, 255, 255, 70), width=2)
    d.text((12 + pad_x - x0, 12 + pad_y - y0), text, font=font, fill=(255, 255, 255, 240))
    return img


def _dag(stage: str) -> Image.Image:
    r, gap = 34, 210
    w = gap * 2 + r * 2 + 120
    img = Image.new("RGBA", (w, 130), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(settings.font_bold, 34)
    cy = 60
    cur = DAG_ORDER.index(stage) if stage in DAG_ORDER else -1
    gold, white = (255, 209, 102), (235, 240, 245)
    for i, name in enumerate(DAG_ORDER):
        cx = 60 + i * gap
        if i < len(DAG_ORDER) - 1:
            done_edge = cur > i or cur == -1
            d.line((cx + r, cy, cx + gap - r, cy),
                   fill=(*white, 200) if done_edge else (*white, 70), width=5)
        if i == cur or cur == -1:
            d.ellipse((cx - r - 8, cy - r - 8, cx + r + 8, cy + r + 8),
                      outline=(*gold, 160), width=3)
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*gold, 235))
            fill = (20, 24, 30, 255)
        elif i < cur:
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*white, 200))
            fill = (20, 24, 30, 255)
        else:
            d.ellipse((cx - r, cy - r, cx + r, cy + r),
                      outline=(*white, 140), width=4, fill=(12, 16, 22, 120))
            fill = (*white, 200)
        letter = name[0].upper()
        bx0, by0, bx1, by1 = d.textbbox((0, 0), letter, font=font)
        d.text((cx - (bx1 - bx0) / 2 - bx0, cy - (by1 - by0) / 2 - by0),
               letter, font=font, fill=fill)
    return img


def overlay_node(state: dict) -> dict:
    run_dir = Path(state["run_dir"])
    for shot in state["shots"]:
        wd = run_dir / shot["id"]
        asset = state["assets"][shot["id"]]
        out = wd / "clip_overlay.mp4"
        clip_dur = ffprobe_duration(asset["clip"])
        cfg = {"stage": shot["stage"], "clip": asset["clip_kind"],
               "sec": round(clip_dur, 2), "v": 4}
        if not is_done(wd, "overlay", cfg, [out]):
            chip = _glass_tile(CHIP_TEXT[shot["stage"]])
            chip_p, dag_p = wd / "ov_chip.png", wd / "ov_dag.png"
            chip.save(chip_p)
            dag = _dag(shot["stage"])
            dag.save(dag_p)
            chip_x, chip_y = (W - chip.width) // 2, 150
            dag_x, dag_y = (W - dag.width) // 2, 1420
            dur = f"{clip_dur:.3f}"
            fade_out = max(clip_dur - 0.6, 1.0)
            sh(["ffmpeg", "-y", "-loglevel", "error", "-i", str(asset["clip"]),
                "-loop", "1", "-t", dur, "-i", str(chip_p),
                "-loop", "1", "-t", dur, "-i", str(dag_p), "-filter_complex",
                f"[1]format=rgba,fade=in:st=0.35:d=0.45:alpha=1,"
                f"fade=out:st={fade_out:.2f}:d=0.4:alpha=1[c];"
                f"[2]format=rgba,fade=in:st=0.7:d=0.45:alpha=1,"
                f"fade=out:st={fade_out:.2f}:d=0.4:alpha=1[d];"
                f"[0][c]overlay={chip_x}:{chip_y}[v1];"
                f"[v1][d]overlay={dag_x}:{dag_y},format=yuv420p",
                "-c:v", "libx264", "-crf", "17", "-preset", "medium",
                "-movflags", "+faststart", str(out)])
            mark_done(wd, "overlay", cfg)
        asset["clip_final"] = str(out)
    return state
