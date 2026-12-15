"""Keyframe (Z-Image Turbo) + image-to-video (FastMetal-5B) for every scene. Resumable.

Usage: python make_i2v.py <clip_dir> [scene_id ...]
scenes.json: style (video tail), key_style (still tail), scenes[] with id, part, prompt, optional key, seed.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

from paths import FASTMETAL as MODEL, FASTVIDEO_PY as PY, FASTVIDEO_REPO, MFLUX_BIN, SCRIPTS, ZIMAGE as ZMODEL

I2V = SCRIPTS / "i2v_generate.py"
ZIMG = MFLUX_BIN / "mflux-generate-z-image-turbo"


def run(cmd, log, cwd=None) -> int:
    with open(log, "w") as fh:
        return subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT).returncode


def main() -> None:
    clip = Path(sys.argv[1]).resolve()
    only = {int(x) for x in sys.argv[2:]}
    spec = json.loads((clip / "scenes.json").read_text())
    out, keys = clip / "out", clip / "keys"
    out.mkdir(exist_ok=True)
    keys.mkdir(exist_ok=True)
    for sc in spec["scenes"]:
        sid = sc["id"]
        if only and sid not in only:
            continue
        seed = sc.get("seed", 100 + sid)
        key, dst = keys / f"k{sid:02d}.png", out / f"s{sid:02d}.mp4"
        if dst.exists() and not only:
            continue
        t0 = time.time()
        rc = 0
        if not key.exists():
            rc = run([ZIMG, "--model", ZMODEL, "--steps", 9, "--width", 1280, "--height", 704, "--seed", seed,
                      "--output", key, "--prompt", f"{sc.get('key', sc['prompt'])} {spec['key_style']}"],
                     keys / f"k{sid:02d}.log")
        if rc == 0:
            # "full": all 121 frames denoised (no RIFE interpolation), ~145 s instead of ~100 s;
            # "last": pin the last frame to the keyframe too, keeps face and colours from drifting
            mode = ["--decode-backend", "taehv-torch"] if sc.get("full") else ["--fast"]
            pin = ["--last", key] if sc.get("last") else []
            rc = run([PY, I2V, key, *pin, "--mlx-checkpoint", MODEL, "--text-encoder-root", MODEL,
                      "--vae-root", MODEL / "vae", "--height", 704, "--width", 1280, "--num-frames", 121, *mode,
                      "--seed", seed, "--output-path", dst, "--prompt", f"{sc['prompt']} {spec['style']}"],
                     out / f"s{sid:02d}.log", cwd=FASTVIDEO_REPO)
        print(f"scene {sid:02d} rc={rc} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
