"""Draw keyframes for a clip. Resumable: existing keys/kNN.png are skipped.

Usage: python make_keys.py <clip_dir> [scene_id ...]   (ids force a redraw)
A scene with "ref": true is drawn by FLUX.2 klein edit from <clip_dir>/ref/*.png (same character),
other scenes by Z-Image Turbo. Prompt = scene "key" (or "prompt") + spec "key_style".
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from paths import FLUX2 as FMODEL, MFLUX_BIN as BIN, ZIMAGE as ZMODEL


def main() -> None:
    clip = Path(sys.argv[1]).resolve()
    only = {int(x) for x in sys.argv[2:]}
    spec = json.loads((clip / "scenes.json").read_text())
    keys = clip / "keys"
    keys.mkdir(exist_ok=True)
    refs = sorted((clip / "ref").glob("*.png"))
    for sc in spec["scenes"]:
        sid = sc["id"]
        dst = keys / f"k{sid:02d}.png"
        if (only and sid not in only) or (dst.exists() and not only):
            continue
        seed = sc.get("key_seed", 500 + sid)
        prompt = f"{sc.get('key', sc['prompt'])} {spec['key_style']}"
        # mflux never overwrites: it appends _1 to the name, so draw into a scratch name and copy over
        tmp = keys / "new" / f"k{sid:02d}_{int(time.time())}.png"
        tmp.parent.mkdir(exist_ok=True)
        size = ["--width", "1280", "--height", "704", "--seed", str(seed), "--output", str(tmp), "--prompt", prompt]
        if sc.get("ref"):
            cmd = [str(BIN / "mflux-generate-flux2-edit"), "--model", str(FMODEL), "--base-model", "flux2-klein-4b",
                   "--image-paths", *map(str, refs), "--steps", "4", "--guidance", "1.0", *size]
        else:
            cmd = [str(BIN / "mflux-generate-z-image-turbo"), "--model", str(ZMODEL), "--steps", "9", *size]
        t0 = time.time()
        with open(keys / f"k{sid:02d}.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            shutil.copyfile(tmp, dst)
        print(f"key {sid:02d} rc={rc} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
