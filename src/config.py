"""Central config. Everything overridable via .env / environment."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_envfile = ROOT / ".env"
if _envfile.exists():
    for line in _envfile.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


class settings:
    comfyui_url = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")
    vlm_base_url = os.environ.get("VLM_BASE_URL", "http://127.0.0.1:8095/v1")
    vlm_model = os.environ.get("VLM_MODEL", "qwen2.5-vl")
    rife_bin = os.environ.get("RIFE_BIN", "/mnt/projects/dev/fluidity-tools/rife.sh")
    wan_workflow = os.environ.get(
        "WAN_WORKFLOW", "/mnt/projects/dev/fluidity-pipeline/workflows/wan22_ti2v_5b.json"
    )
    runs_dir = Path(os.environ.get("RUNS_DIR", str(ROOT / "runs")))
    episodes_dir = ROOT / "episodes"

    # render
    out_w = 1080
    out_h = 1920
    parallax_amp_px = float(os.environ.get("PARALLAX_AMP", "26"))  # max px shift at 1080p
    zoom_amp = float(os.environ.get("ZOOM_AMP", "0.075"))
    focal_plane = 0.42        # depth value that stays still
    depth_model = "depth-anything/Depth-Anything-V2-Small-hf"

    # hero / QC
    max_qc_retries = int(os.environ.get("MAX_QC_RETRIES", "2"))
    gen_timeout_s = int(os.environ.get("GEN_TIMEOUT_S", "1800"))
    hero_w, hero_h = 704, 1280            # Wan 2.2 5B portrait
    hero_frames = 121                     # ~5s @ 24fps
    hero_fps = 24

    # audio
    tts_voice = os.environ.get("TTS_VOICE", "am_michael")
    tts_speed = float(os.environ.get("TTS_SPEED", "1.0"))

    font_bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    font_reg = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
