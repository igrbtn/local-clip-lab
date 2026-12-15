"""Generate every scene of a clip with FastMetal-5B. Resumable: existing mp4 files are skipped.

Usage: python make_scenes.py <clip_dir> [scene_id ...]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

from paths import FASTMETAL as MODEL, FASTVIDEO_PY as PY, FASTVIDEO_REPO

SCRIPT = FASTVIDEO_REPO / "examples" / "inference" / "basic" / "mlx_wan22_generate.py"


def main() -> None:
    clip = Path(sys.argv[1]).resolve()
    only = {int(x) for x in sys.argv[2:]}
    spec = json.loads((clip / "scenes.json").read_text())
    out = clip / "out"
    out.mkdir(exist_ok=True)
    for sc in spec["scenes"]:
        sid = sc["id"]
        if only and sid not in only:
            continue
        dst = out / f"s{sid:02d}.mp4"
        if dst.exists() and not only:
            continue
        t0 = time.time()
        cmd = [
            str(PY), str(SCRIPT),
            "--mlx-checkpoint", str(MODEL), "--text-encoder-root", str(MODEL),
            "--vae-root", str(MODEL / "vae"),
            "--height", "704", "--width", "1280", "--num-frames", "121", "--fast",
            "--seed", str(sc.get("seed", 100 + sid)),
            "--output-path", str(dst),
            "--prompt", f"{sc['prompt']} {spec['style']}",
        ]
        with open(out / f"s{sid:02d}.log", "w") as log:
            rc = subprocess.run(cmd, cwd=FASTVIDEO_REPO, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"scene {sid:02d} rc={rc} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
