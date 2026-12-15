"""Put crisp slides on the screen of talk.mp4 by time and mux the TTS voice."""
import subprocess

import cv2
import numpy as np

from screen import layer, paste

SLIDES = [(0.0, "slide1.png"), (1.6, "slide2.png"), (6.5, "slide3.png")]
cap = cv2.VideoCapture("talk.mp4")
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
h, w = frames[0].shape[:2]
# camera drift check: the screen bezel area should not move
a = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
b = cv2.cvtColor(frames[-1], cv2.COLOR_BGR2GRAY).astype(np.float32)
shift, resp = cv2.phaseCorrelate(a[:, :780], b[:, :780])
print("screen drift first->last px", np.round(shift, 2), "resp", round(resp, 2))
layers = {p: layer(p, frames[0].shape) for _, p in SLIDES}
ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                       "-r", "24", "-i", "-", "-i", "voice.wav", "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
                       "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest",
                       "-movflags", "+faststart", "lecture.mp4"], stdin=subprocess.PIPE)
for i, f in enumerate(frames):
    t = i / 24
    cur = [p for s, p in SLIDES if t >= s][-1]
    ff.stdin.write(paste(f, layers[cur]).tobytes())
ff.stdin.close()
ff.wait()
print("written lecture.mp4", len(frames), "frames")
