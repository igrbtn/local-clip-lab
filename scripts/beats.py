"""Beat grid of a track for assemble.py.

Usage: python beats.py <audio> <clip_dir>   -> <clip_dir>/beats.json (beat times in seconds)
"""
import json
import sys
from pathlib import Path

import librosa


def main() -> None:
    audio, clip = sys.argv[1], Path(sys.argv[2])
    y, sr = librosa.load(audio, sr=22050, mono=True)
    tempo, frames = librosa.beat.beat_track(y=y, sr=sr)
    times = librosa.frames_to_time(frames, sr=sr).round(3).tolist()
    (clip / "beats.json").write_text(json.dumps(times))
    print(f"tempo {float(tempo):.1f} bpm, {len(times)} beats")


if __name__ == "__main__":
    main()
