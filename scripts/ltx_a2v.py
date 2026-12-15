"""Make a character sing or talk: LTX-2.5 audio-to-video from one keyframe and a voice track.

Usage: python ltx_a2v.py <key.png> <voice.wav> <out.mp4> "<prompt>" [--start SEC] [--seconds SEC] [--seed N]
The voice must be clean (no music): split a song with `demucs --two-stems vocals`, or use a TTS file.
The output carries the model's own reconstruction of the audio; mux the original track over it afterwards.
"""
import argparse
import subprocess

from paths import LTX_BIN, LTX_PACK


def frames_for(seconds: float, fps: int = 24) -> int:
    # LTX needs 8k+1 frames
    return max(9, int(seconds * fps) // 8 * 8 + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("voice")
    ap.add_argument("out")
    ap.add_argument("prompt")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    subprocess.run([str(LTX_BIN), "a2v", "--distilled", "--low-ram", "--model", str(LTX_PACK),
                    "--audio", a.voice, "--audio-start", str(a.start), "--image", a.key,
                    "-H", "704", "-W", "1280", "-f", str(frames_for(a.seconds)), "--frame-rate", "24",
                    "--seed", str(a.seed), "-o", a.out, "--prompt", a.prompt], check=True)


if __name__ == "__main__":
    main()
