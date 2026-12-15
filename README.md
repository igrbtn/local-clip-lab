# local-clip-lab

Music videos, singing and talking characters made entirely on one Apple Silicon laptop
(MacBook M5 Pro, 24 GB unified memory). No cloud APIs: song, keyframes, video and lip sync all run locally.

This repo is the set of scripts and the notes from a few days of trying. It contains no model weights:
each model is downloaded from its own page under its own licence.

## Pipeline

```
song (ACE Music)            -> track.mp3
beats.py                    -> beats.json                      beat grid for the cuts
scenes.json (hand-written)  -> one prompt per scene, song part, flags
make_keys.py                -> keys/kNN.png                    keyframe per scene (Z-Image Turbo, FLUX.2 klein edit for a recurring character)
make_i2v.py  or ltx_i2v.py  -> out/sNN.mp4                     image-to-video per scene (FastMetal-5B or LTX-2.5)
color_match.py              -> out_cm/sNN.mp4                  FastMetal only: pull colours back to the keyframe
assemble.py                 -> clip.mp4                        cuts on the beat grid, original track muxed
ltx_a2v.py                  -> sing.mp4                        a character singing or talking to a voice track
```

## Models and measured numbers

All numbers are from the M5 Pro 24 GB, one job on the GPU at a time.

| Step | Model / tool | Time | Peak memory |
|---|---|---|---|
| Song, 3 min | ACE Music v1 Flash (MLX) | ~78 s | - |
| Vocal split, 2 min track | Demucs htdemucs, MPS | 25 s | small |
| Russian TTS, 10 s | Piper `ru_RU-irina-medium` | ~1 s | small |
| Keyframe 1280x704 | Z-Image Turbo, 4-bit (mflux) | ~27 s | 4.4 GB |
| Keyframe of a recurring character | FLUX.2 klein 4B edit, 8-bit, 2 reference images | 28-40 s | ~8 GB |
| Text-to-video 5 s 1280x704 | FastMetal-5B (Wan 2.2 TI2V-5B, MLX) `--fast` | ~100 s | ~10 GB |
| Image-to-video 5 s, same model | `i2v_generate.py` (own sampler) `--fast` | ~100-110 s | ~10 GB |
| Same, all 121 frames denoised | `--decode-backend taehv-torch` | ~145 s | 11.7 GB |
| Image-to-video 4 s 1280x704 | LTX-2.5 q8 `--distilled --low-ram` | 216-236 s | 22 GB |
| Singing / talking 4 s | LTX-2.5 q8 `a2v --distilled --low-ram` | 393 s | 22 GB |
| Talking 10.4 s (249 frames) | same | 787 s | 22 GB |

A 4-minute clip of 68 scenes on FastMetal took about two hours of generation.

## Findings

**Quality ladder.** Text-only FastMetal clips look a year old. A drawn keyframe per scene plus image-to-video
is the biggest single step up. LTX-2.5 on the same keyframes is the next one: colours stay as on the
keyframe, the face and tattoos of the character hold for the whole scene, motion makes sense.

**Image-to-video on FastMetal.** The stock MLX script is text-only. `i2v_generate.py` monkeypatches the DMD
sampler: the first latent frame is the VAE-encoded keyframe, kept clean (t=0) at every step. `--last` pins the
last latent frame as well. Pinning the last frame to the same keyframe:
- keeps the face and hair colour from drifting over 5 seconds;
- stops the model from inventing people in empty shots ("no people" in the prompt does not help).

**Colour drift.** Palette words in the video prompt (neon, violet glow) make FastMetal flood every frame with
them. Keep palette words in the keyframe prompt only; the video prompt says "natural muted colors, low
saturation, consistent lighting". `color_match.py` then moves LAB statistics towards the keyframe at
strength 0.6. LTX-2.5 does not need this.

**Keyframes with a recurring character** (FLUX.2 klein edit from reference images):
- Say "one head with one face, exactly two arms and two hands, she is the only person in the image".
  Without it we got three hands and a merged profile + three-quarter face.
- One unambiguous head angle per shot.
- Name the location explicitly, or the character drifts to a cafe or a balcony.
- "No reflections of people in the glass", "plain laptop without a logo".
- Draw 2-3 seeds and look at full size: contact sheets hide extra hands.
- mflux never overwrites an output file (it writes `name_1.png`); `make_keys.py` draws into a scratch name.

**Singing and talking** (`ltx_a2v.py`): LTX-2.5 `a2v` animates the keyframe to a clean voice track. Split
vocals from the song with Demucs first. Front-facing head-and-shoulders keyframes with no hands or objects
near the face work best: a hand holding a cup smeared in the first try. Ask for "sings softly and with
restraint", otherwise the expression turns theatrical. Mux the original audio over the result.

**Talking head with slides** (`examples/lecture/`): a keyframe of the character next to a blank wall screen,
the first slide warped onto the screen before animation (`screen.py`, corners measured once on the keyframe),
voice from Piper `ru_RU-irina-medium`, then LTX `a2v` with "static locked-off camera, the screen stays still".
The camera did not move (phase correlation 0.01 px over 10 s), so `overlay.py` pastes crisp slides over the
generated screen by time and muxes the TTS voice. Generated text on screens is always mush; real slides on top
are sharp. Write foreign product names phonetically for the TTS ("Эксчейндж").

**What did not work on 24 GB**
- Full Wan 2.2 VAE decode instead of the tiny TAEHV decoder: CPU fp32 did not finish in 35 min, MPS ran out
  of memory.
- MLX TAEHV decode of all 121 frames: out of memory; the torch TAEHV backend works.
- Z-Image at 8 bits: went to 21 GB of swap. Save a 4-bit copy once with `mflux-save -q 4`.
- Wan 2.2 14B: does not fit.
- Running two GPU jobs at once (keyframes while a video renders): both slow down several times.

## Setup

Default layout under `~/models` (override any path with the variables in `scripts/paths.py`):

| Path | What |
|---|---|
| `fastvideo/repo`, `fastvideo/venv` | `git clone https://github.com/hao-ai-lab/FastVideo`, `uv pip install '.[mlx]'` |
| `fastvideo/FastMetal-5B-QAD` | `hf download FastVideo/FastMetal-5B-QAD` |
| `mflux-venv` | `uv pip install mflux` |
| `z-image-turbo-q4` | `mflux-save --model z-image-turbo -q 4 --path ...` |
| `flux2-klein-4b-q8` | FLUX.2 klein 4B, 8-bit, saved with `mflux-save` |
| `ltx/repo` | `git clone https://github.com/dgrauet/ltx-2-mlx`, `uv sync --all-extras` |
| `ltx/ltx-2.5-mlx-q8` | `hf download dgrauet/ltx-2.5-mlx-q8` (gated: accept the LTX-2.x Community License on Hugging Face first) |
| `demucs-venv` | `uv pip install demucs soundfile` |

The FastMetal scripts also need `opencv-python`, `librosa` and `ffmpeg`.

## Usage

```bash
python scripts/beats.py track.mp3 myclip
python scripts/make_keys.py myclip               # keyframes, resumable
python scripts/ltx_i2v.py myclip 1 2 3           # LTX-2.5 per scene ids
CLIP_LEN=4 SCENES_DIR=ltx python scripts/assemble.py myclip track.mp3 clip.mp4
```

`examples/ping-scenes.json` is the scene list of a 2-minute drum and bass clip: song parts, keyframe prompts,
video prompts, and the per-scene flags `ref` (draw from reference images), `full` (all frames) and `last`
(pin the last frame).

For a singing shot:

```bash
demucs --two-stems vocals -n htdemucs -d mps -o sep track.mp3
python scripts/ltx_a2v.py key.png sep/htdemucs/track/vocals.wav sing.mp4 \
  "Head and shoulders portrait, she sings softly, lips in sync with the vocal, hands out of frame" --start 50
ffmpeg -i sing.mp4 -ss 50 -t 4.05 -i track.mp3 -map 0:v -map 1:a -c:v copy -c:a aac -shortest sing-mix.mp4
```

## Licences

Code: MIT. Models keep their own licences: FastVideo (Apache-2.0), LTX-2.x (LTX-2.x Community License,
gated), FLUX.2 klein, Z-Image Turbo, ACE Music, Demucs (MIT), Piper voices - check each model page before
publishing what you make with them.
