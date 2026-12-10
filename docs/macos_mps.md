# Running MuseTalk v1.5 on Apple Silicon (MPS)

This document describes the macOS/Apple-Silicon compatibility patches and the inference
speed work that went into this branch, plus the measured results.

## Target environment

| Item | Value |
| --- | --- |
| Machine | MacBook Air, Apple M5, 32 GB unified memory |
| OS | macOS 26.6.2 (arm64) |
| Python | 3.12 |
| PyTorch | 2.15.0, MPS backend enabled |
| Model | MuseTalk v1.5 (`musetalkV15/unet.pth`, sd-vae, whisper) |

There is no CUDA on this machine, so everything runs on the MPS backend or on CPU.

## Compatibility patches

1. **Device selection (`scripts/inference.py`)** — CUDA → MPS → CPU fallback instead of
   CUDA-or-CPU only.
2. **`torch.load` weights (`weights_only=False`)** — PyTorch 2.6+ defaults to
   `weights_only=True`, which breaks loading the provided checkpoints (UNet, sd-vae,
   whisper, face-parsing, SFD). Affected files: `musetalk/models/unet.py`,
   `musetalk/whisper/whisper/__init__.py`, `musetalk/utils/face_parsing/__init__.py`,
   `musetalk/utils/face_parsing/resnet.py`,
   `musetalk/utils/face_detection/detection/sfd/sfd_detector.py`.
3. **Face parsing on MPS (`musetalk/utils/face_parsing/__init__.py`)** — the network and
   input tensor now follow the selected device, and non-RGB images are converted before
   inference.
4. **Preprocessing without DWPose (`musetalk/utils/preprocessing.py`)** — DWPose
   (mmpose/mmcv) does not build on arm64 macOS. The replacement uses the bundled SFD
   detector, expands the box upwards by 10% to include the forehead, and applies a
   temporal median filter. Note: the bundled SFD detector only accepts `cpu`/`cuda`,
   so detection itself stays on CPU while UNet/VAE run on MPS.
5. **Frame integrity (`scripts/inference.py`)** — a missed detection or a failed blend
   used to leave a hole in the output PNG sequence. `ffmpeg`'s image sequence reader
   stops at the first missing index, so the video track ended early while the audio kept
   playing (the "freeze after N seconds" symptom). Now:
   - every index is written; a failed blend falls back to the original frame;
   - missing indices are patched before encoding;
   - a `[frame check]` line reports `expected / written / fallback / filled_gap`;
   - encoding uses `-start_number 0`.

## Speed work

| Stage | Before | After | Speed-up |
| --- | --- | --- | --- |
| Face detection, 724 frames @ 720×1280 | 496 s (per-frame SFD, full resolution) | 47 s (half-resolution, detect every 3rd frame, interpolate) | ~10.5× |
| UNet/VAE inference | batch 4 | batch 8 | ~1.2–1.3× |
| End-to-end, 30 s clip (722 frames) | ~18 min | ~9.8 min | ~1.8× |
| End-to-end, 8 s clip (192 frames) | — | 2 min 27 s (including model load) | reference point |

Detection details: detection runs at `DET_SCALE = 0.5` (box mapped back to full
resolution), `DET_STEP = 3` (interpolate the skipped frames), `DET_BATCH = 1`
(single-image calls measured faster than batched calls on this machine). Missed
detections are interpolated from neighbouring frames instead of being dropped.

## Memory footprint

Measured on the reference machine with `/usr/bin/time -l` (8 s clip, 192 frames,
720x1280). "Peak footprint" is the macOS figure that includes MPS allocations;
"max RSS" is the resident part.

| Run | Batch | Wall time | Max RSS | Peak footprint |
| --- | --- | --- | --- | --- |
| 192 frames | 8 | 138 s | 2.7 GB | 12.3 GB |
| 192 frames | 4 | 165 s | 5.0 GB | 12.3 GB |

Weights are ~3.6 GB (UNet 3.2 GB fp32 + sd-vae + whisper), so the footprint is
dominated by the model, not by the batch size: batch 8 is ~17% faster than batch 4
at the same peak. On unified-memory machines the MPS pool competes with the OS, so
`scripts/inference.py` caps batch 8 down to 4 when total RAM is below 24 GB
(`[mem guard]` is printed). Long clips also hold every decoded frame in RAM
(720x1280 RGB ≈ 2.6 MB/frame, i.e. ~1.9 GB for 724 frames), keep that in mind on
16 GB machines.

## Quality notes

- Model weights, precision (fp32) and the UNet/VAE configuration are unchanged.
- The temporal median filter and the 10% upward box expansion are kept, so the mouth
  region is placed as before.
- Sampling every 3rd frame for detection is safe for talking-head footage: the box moves
  slowly and is interpolated plus smoothed; a still-visible 8 s clip was used to verify
  that lip sync and blending quality are unaffected.
- Optional future step: run VAE/UNet in fp16 on MPS for another estimated 30–40% speed-up,
  at the cost of slight visual difference.

## Usage

```bash
python -m scripts.inference \
  --inference_config configs/inference/mac_example.yaml \
  --unet_model_path models/musetalkV15/unet.pth \
  --unet_config models/musetalkV15/musetalk.json \
  --version v15 \
  --result_dir ./results/demo \
  --batch_size 8
```

Config format (see `configs/inference/mac_example.yaml`):

```yaml
task_0:
  video_path: "./data/video/yongen.mp4"
  audio_path: "./data/audio/yongen.wav"
```

Output is written to `<result_dir>/<version>/<video_basename>_<audio_basename>.mp4`.
Expect roughly 0.45–0.55 s per output frame on an M5 with `--batch_size 8`.
