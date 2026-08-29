"""v2 assemble: hard-cut timeline of [shot, bridge, shot, bridge, ...].
Generative FLF2V bridges carry the transitions (a missing bridge = plain cut),
VO placed at each shot's true start, ASS captions burned, loudnorm."""
from pathlib import Path

from config import settings
from util import ffprobe_duration, sh

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,DejaVu Sans,58,&H00FFFFFF,&H00FFFFFF,&H00101418,&H96000000,-1,0,0,0,100,100,0,0,1,3,2,2,90,90,190,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ts(sec: float) -> str:
    h = int(sec // 3600)
    m = int(sec % 3600 // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def assemble_node(state: dict) -> dict:
    run_dir = Path(state["run_dir"])
    final_dir = run_dir / "final"
    final_dir.mkdir(exist_ok=True)
    fps = state["cfg"]["fps"]
    shots = state["shots"]

    # ordered timeline: bridge (if any) precedes its shot
    segments = []  # (path, shot_or_None)
    for s in shots:
        asset = state["assets"][s["id"]]
        if asset.get("bridge"):
            segments.append((asset["bridge"], None))
        segments.append((asset["clip_final"], s))

    durs = [ffprobe_duration(p) for p, _ in segments]
    starts = []
    t = 0.0
    for d in durs:
        starts.append(t)
        t += d
    total = t

    ass = ASS_HEADER
    for (path, s), st, d in zip(segments, starts, durs):
        if s is None:
            continue
        ass += (f"Dialogue: 0,{_ts(st + 0.25)},{_ts(st + d - 0.15)},Cap,,0,0,190,,"
                f"{s['caption'].replace(chr(10), chr(92) + 'N')}\n")
    ass_path = final_dir / "captions.ass"
    ass_path.write_text(ass)

    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for p, _ in segments:
        cmd += ["-i", p]
    vo_inputs = []  # (input_idx, start_seconds)
    for (path, s), st in zip(segments, starts):
        if s is None:
            continue
        vo = state["assets"][s["id"]].get("vo")
        if vo:
            vo_inputs.append((cmd.count("-i"), st + 0.15))
            cmd += ["-i", vo]

    fc = ["".join(f"[{i}:v]" for i in range(len(segments)))
          + f"concat=n={len(segments)}:v=1:a=0[vcat]",
          f"[vcat]subtitles={ass_path}:fontsdir=/usr/share/fonts,format=yuv420p[vout]"]
    amaps = []
    for idx, st in vo_inputs:
        ms = int(st * 1000)
        fc.append(f"[{idx}:a]adelay={ms}|{ms}[a{idx}]")
        amaps.append(f"[a{idx}]")
    if amaps:
        fc.append("".join(amaps)
                  + f"amix=inputs={len(amaps)}:duration=longest:normalize=0,"
                    f"apad=whole_dur={total:.3f},loudnorm=I=-16:TP=-1.5:LRA=11[aout]")

    out_mp4 = final_dir / f"{state['cfg']['episode']}_ep1_9x16.mp4"
    cmd += ["-filter_complex", ";".join(fc), "-map", "[vout]"]
    if amaps:
        cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-r", str(fps),
            "-t", f"{total:.3f}", "-movflags", "+faststart", str(out_mp4)]
    sh(cmd)
    state["final"] = str(out_mp4)
    return state
