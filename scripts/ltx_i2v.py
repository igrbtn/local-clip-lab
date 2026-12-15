"""LTX-2.5 (MLX, q8, --distilled --low-ram) image-to-video for scenes of a clip.

Usage: python ltx_i2v.py <clip_dir> <id> [id ...]   -> <clip_dir>/ltx/lNN.mp4 + lNN.log
"""
import json
import subprocess
import sys
import time
from pathlib import Path

from paths import LTX_BIN as LTX, LTX_PACK as PACK
clip = Path(sys.argv[1]).resolve()
spec = json.loads((clip / "scenes.json").read_text())
(clip / "ltx").mkdir(exist_ok=True)
for i in map(int, sys.argv[2:]):
    sc = next(s for s in spec["scenes"] if s["id"] == i)
    key = clip / "keys" / f"k{i:02d}.png"
    img = ["--image", str(key)]
    if sc.get("last"):
        img = ["--image", str(key), "0", "1.0", "--image", str(key), "96", "1.0"]
    cmd = ["/usr/bin/time", "-l", str(LTX), "generate", "--model", str(PACK), "--distilled", "--low-ram",
           "--no-audio", *img, "-H", "704", "-W", "1280", "-f", "97", "--frame-rate", "24",
           "--seed", str(sc.get("seed", i)), "-o", str(clip / "ltx" / f"l{i:02d}.mp4"),
           "--prompt", sc["prompt"] + " " + spec["style"]]
    t = time.time()
    with open(clip / "ltx" / f"l{i:02d}.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"l{i:02d} rc={rc} {round(time.time() - t)}s", flush=True)
