"""Where the models and tools live. Defaults follow the layout in the README; every path can be overridden
with an environment variable."""
import os
from pathlib import Path


def _p(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


MODELS = _p("CLIP_MODELS", Path.home() / "models")
SCRIPTS = Path(__file__).resolve().parent

FASTVIDEO = _p("FASTVIDEO_ROOT", MODELS / "fastvideo")  # contains repo/ (git clone) and venv/
FASTVIDEO_REPO = FASTVIDEO / "repo"
FASTVIDEO_PY = FASTVIDEO / "venv" / "bin" / "python"
FASTMETAL = _p("FASTMETAL_MODEL", FASTVIDEO / "FastMetal-5B-QAD")

MFLUX_BIN = _p("MFLUX_BIN", MODELS / "mflux-venv" / "bin")
ZIMAGE = _p("ZIMAGE_MODEL", MODELS / "z-image-turbo-q4")
FLUX2 = _p("FLUX2_MODEL", MODELS / "flux2-klein-4b-q8")

LTX_BIN = _p("LTX_BIN", MODELS / "ltx" / "repo" / ".venv" / "bin" / "ltx-2-mlx")
LTX_PACK = _p("LTX_PACK", MODELS / "ltx" / "ltx-2.5-mlx-q8")
