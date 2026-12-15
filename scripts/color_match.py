"""Pull every i2v scene back to the colours of its keyframe (the video model oversaturates).

Usage: python color_match.py <clip_dir> [strength 0..1]
Reads out/sNN.mp4 + keys/kNN.png, writes out_cm/sNN.mp4. Per-frame LAB mean/std are smoothed
over time and moved towards the keyframe statistics.
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def stats(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = lab.reshape(-1, 3)
    return flat.mean(0), flat.std(0) + 1e-3


def main() -> None:
    clip = Path(sys.argv[1]).resolve()
    strength = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
    dst_dir = clip / "out_cm"
    dst_dir.mkdir(exist_ok=True)
    for src in sorted((clip / "out").glob("s*.mp4")):
        key = clip / "keys" / f"k{src.stem[1:]}.png"
        cap = cv2.VideoCapture(str(src))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32))
        cap.release()
        h, w = frames[0].shape[:2]
        kimg = cv2.resize(cv2.imread(str(key)), (w, h), interpolation=cv2.INTER_AREA)
        k_mean, k_std = stats(cv2.cvtColor(kimg, cv2.COLOR_BGR2LAB).astype(np.float32))
        st = np.array([np.concatenate(stats(f[::4, ::4])) for f in frames])
        win = np.ones(25) / 25
        st = np.stack([np.convolve(np.pad(st[:, i], 12, mode="edge"), win, mode="valid") for i in range(6)], 1)
        ff = subprocess.Popen([
            "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
            "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
            str(dst_dir / src.name)], stdin=subprocess.PIPE)
        for f, s in zip(frames, st):
            mean, std = s[:3], s[3:]
            gain = np.clip(k_std / std, 0.55, 1.15) ** strength
            shift = strength * (k_mean - mean)
            # lightness follows the keyframe only halfway: scenes legitimately get brighter or darker
            shift[0] *= 0.5
            gain[0] = gain[0] ** 0.5
            out = np.clip((f - mean) * gain + mean + shift, 0, 255).astype(np.uint8)
            ff.stdin.write(cv2.cvtColor(out, cv2.COLOR_LAB2BGR).tobytes())
        ff.stdin.close()
        ff.wait()
        print(f"{src.name} gain a/b {np.clip(k_std / st[-1, 3:], 0.55, 1.15)[1:].round(2)}", flush=True)


if __name__ == "__main__":
    main()
