"""Kokoro TTS voiceover per shot. Sets the authoritative shot duration:
render_seconds = max(manifest seconds, vo + 0.6s breathing room).
Fail-closed: TTS failure -> captions-only episode, recorded in degraded[]."""
from pathlib import Path

import numpy as np
import soundfile as sf

from config import settings
from util import is_done, mark_done


def vo_node(state: dict) -> dict:
    run_dir = Path(state["run_dir"])
    try:
        from kokoro import KPipeline
        pipe = None
        for shot in state["shots"]:
            wd = run_dir / shot["id"]
            out = wd / "vo.wav"
            cfg = {"text": shot["vo"], "voice": settings.tts_voice, "speed": settings.tts_speed}
            if not is_done(wd, "vo", cfg, [out]):
                if pipe is None:
                    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
                chunks = [audio for _, _, audio in
                          pipe(shot["vo"], voice=settings.tts_voice, speed=settings.tts_speed)]
                audio = np.concatenate([np.asarray(c) for c in chunks])
                sf.write(out, audio, 24000)
                mark_done(wd, "vo", cfg)
            info = sf.info(out)
            dur = info.frames / info.samplerate
            shot["render_seconds"] = max(float(shot["seconds"]), dur + 0.6)
            state["assets"][shot["id"]]["vo"] = str(out)
            state["assets"][shot["id"]]["vo_seconds"] = dur
    except Exception as e:  # noqa: BLE001 — any TTS failure degrades honestly
        state["degraded"].append(f"vo: TTS unavailable ({type(e).__name__}: {e}) — captions only")
        for shot in state["shots"]:
            shot["render_seconds"] = float(shot["seconds"])
    return state
