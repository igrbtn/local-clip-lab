"""Cut scenes on the beat grid of the track and mux the audio.

Usage: python assemble.py <clip_dir> <audio> <output.mp4>
Needs <clip_dir>/scenes.json, beats.json (beat times, seconds) and out/sNN.mp4.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

BEATS = {"chorus1": 6, "chorus2": 6, "final": 6}
CLIP_LEN = float(os.environ.get("CLIP_LEN", 5.0))  # seconds per generated scene (LTX: 4.0)


def plan_cuts(scenes: list[dict], beats: list[float], per_part: dict, total: float) -> list[tuple[dict, float, float]]:
    """Scene i ends after a number of beats that depends on its song part; the last scene runs to the end.
    Cut points are rounded to whole frames at 24 fps."""
    t, idx, plan = 0.0, 0, []
    for n, sc in enumerate(scenes):
        idx += per_part.get("first", 5) if n == 0 else per_part.get(sc["part"], per_part.get("default", 8))
        end = total if n == len(scenes) - 1 or idx >= len(beats) else beats[idx]
        end = round(end * 24) / 24
        if end - t <= 0:
            break
        plan.append((sc, t, end))
        t = end
    return plan


def main() -> None:
    clip, audio, dst = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    spec = json.loads((clip / "scenes.json").read_text())
    scenes = spec["scenes"]
    # optional per-clip override: {"default": 8, "first": 5, "<part>": n}
    per_part = spec.get("beats", {**BEATS, "default": 8, "first": 5})
    beats = json.loads((clip / "beats.json").read_text())
    total = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", audio]))
    seg_dir = clip / "seg"
    seg_dir.mkdir(exist_ok=True)

    parts = []
    for sc, t, end in plan_cuts(scenes, beats, per_part, total):
        dur = end - t
        # a scene longer than the source clip is slowed down to fit
        speed = max(1.0, dur / (CLIP_LEN - 0.05))
        seg = seg_dir / f"{sc['id']:02d}.mp4"
        src = clip / os.environ.get("SCENES_DIR", "out") / f"s{sc['id']:02d}.mp4"
        subprocess.run([
            "ffmpeg", "-loglevel", "error", "-y", "-i", str(src),
            "-vf", f"setpts={speed:.4f}*PTS,fps=24,format=yuv420p", "-t", f"{dur:.4f}",
            "-an", "-c:v", "libx264", "-crf", "18", "-preset", "medium", str(seg)], check=True)
        parts.append(f"file '{seg.resolve()}'\n")
        print(f"scene {sc['id']:02d} {sc['part']:<11} {t:7.2f} -> {end:7.2f} ({dur:.2f}s x{speed:.2f})")

    lst = clip / "concat.txt"
    lst.write_text("".join(parts))
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", audio,
        "-vf", f"fade=in:st=0:d=1,fade=out:st={total - 2:.2f}:d=2",
        "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", dst], check=True)
    print("written", dst)


if __name__ == "__main__":
    main()
