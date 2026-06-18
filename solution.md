# Dog Activity Classification — Solution

## Architecture

Single file `run_pipeline.py` with five components:

```
CONFIG            – all thresholds and weights, no magic numbers inline
WatermarkMask     – detect animated overlay pixels from IMU-quiet frames
VideoClassifier   – YOLOv8n dog detection + masked optical flow → P_video
ImuClassifier     – accel/gyro CSV parser → per-window intensity → P_imu
fuse()            – reliability-weighted fusion + IMU-streak cap + hard override + label smoothing
```

---

## Vision Model

**YOLOv8n, COCO-pretrained, dog class 16 only.**

Chosen over alternatives for three reasons:

- Weight file is ~6 MB and runs on CPU in <500 ms/frame — no GPU needed.
- Produces a bounding box *and* a detection confidence score; the confidence
  is used directly as the video stream reliability weight, so low-confidence
  detections automatically reduce the video's influence on the fused decision.
- Action-recognition nets (SlowFast, X3D) are too heavy for CPU-only inference
  and overkill for a binary Active/Static label.

Video is subsampled to `analysis_fps = 10` (every ~3rd frame at native 29.97 fps),
giving ~220 frames for a 22-second clip.

---

## Animated Watermark Masking

Videos with animated overlays produce false optical flow inside the dog bbox —
up to 3.5–4.2 px/frame even when the IMU collar is completely flat (accel std
< 0.03 g). `WatermarkMask` eliminates this before any flow is computed.

**Build phase** (runs once before video processing):

1. Walk 500 ms bins; collect up to 10 frames where IMU accel std < `imu_static_floor`
   (0.05 g). When the collar is still, any pixel that still varies must be the overlay.
2. Compute per-pixel temporal standard deviation across those quiet frames.
3. Threshold at the `wm_percentile` (90th percentile) → binary mask.
4. Dilate with a 9 × 9 kernel to cover overlay edges.

**Use phase** (per motion computation):

The `valid_flow_mean()` method returns the mean Farnebäck flow magnitude over only
the unmasked pixels in the bbox ROI. This reduces the false flow reading to
dog-only levels and directly corrects several misclassified bins.

If fewer than 3 quiet windows are found (e.g. dog is active throughout), masking
is disabled gracefully.

---

## Motion Signal (Video → P_video)

Two complementary signals between consecutive sampled frames where the dog is detected:

1. **Bbox centroid displacement** / frame diagonal, scaled by `disp_scale` (5.0).
   Catches whole-body translation (walking, running).
2. **Farnebäck optical flow magnitude** inside the union of both bboxes, with
   watermark pixels zeroed out. Catches in-place motion (legs, head, tail).

```
motion_score = bbox_blend × displacement_norm + (1 − bbox_blend) × flow_norm
             = 0.55 × disp_norm + 0.45 × masked_flow_norm

P_video = logistic(motion_score, k=12, x0=0.10)
```

When no dog is detected, `P_video = 0.35` and `video_reliability = 0.20`,
handing effective authority to the IMU.

---

## IMU Classification (Sensor → P_imu)

CSV columns auto-detected (handles `accel_x / ax / acc_x`, `timestamp_ms / time / t`,
optional gyro). Timestamp units auto-detected and re-zeroed to ms-from-start.

Per 500 ms window:

```
a_dyn      = accel_window − mean(accel_window)    # removes static 1 g gravity bias
imu_intensity = std(‖a_dyn‖) + gyro_weight × mean(‖gyro‖) / gyro_scale
              = std(‖a_dyn‖) + 0.30 × mean(‖gyro‖) / 80.0

P_imu = logistic(imu_intensity, k=12, x0=0.12)
```

Subtracting the per-window mean is orientation-invariant — works regardless of
how the collar is mounted or tilted.

---

## Fusion, Override, and Smoothing

**Reliability-weighted blend:**

```
w_v      = w_video × video_reliability = 0.45 × det_conf
w_i      = w_imu   × 1.0              = 0.55
P_active = (w_v × P_video + w_i × P_imu) / (w_v + w_i)
```

IMU is weighted higher (0.55 vs 0.45) because it is unaffected by camera occlusion
or animated overlays; cross-signal analysis confirmed it is the more reliable sensor.

**IMU quiet-streak cap:**

```python
imu_quiet_streak = imu_quiet_streak + 1 if P_imu < 0.35 else 0
if imu_quiet_streak >= 2:
    video_rel = min(video_rel, 0.15)   # suppress video after 2+ consecutive quiet bins
```

When the collar has been flat for 2 or more consecutive 500 ms windows, the video
reliability is capped at 0.15 regardless of detection confidence. This prevents
optical flow noise (animated watermark, slow camera drift) from outvoting a
sustained IMU static signal. The cap resets the moment the collar becomes active
again, so genuine Active→Static→Active transitions are not distorted.

**Hard override** (guaranteed, not just emergent from weights):

```python
if P_imu >= 0.80 and P_video < 0.50:
    final = "Active"          # collar shaking, camera blind → trust collar
else:
    final = "Active" if P_active >= 0.50 else "Static"
```

**3-point majority vote** (applied after all bins are computed):

A bin whose two neighbours both carry the opposite label is flipped; its confidence
is inverted. Boundary bins are unchanged. Eliminates isolated single-bin noise spikes
without distorting genuine transitions.

---

## Output Format

`timeline.json` — sampled at 2 Hz over the overlap of video and IMU duration:

```json
[
  {"timestamp_ms": 0,    "activity": "Active", "confidence": 0.9010},
  {"timestamp_ms": 500,  "activity": "Active", "confidence": 0.8137},
  ...
]
```

---

## Self-Tests (`--selftest`)

Five synthetic assertions, no external files or model download required:

| # | Scenario | Assertion |
|---|----------|-----------|
| 1 | IMU spikes + no dog visible | Every output point = Active (override path) |
| 2 | Schema check on test 1 output | Correct keys, types, confidence ∈ [0, 1] |
| 3 | Shape check on test 1 output | Monotonic timestamps, uniform 500 ms spacing |
| 4 | Near-zero IMU + static video | Every point = Static |
| 5 | One noisy Active bin surrounded by Static | Bin suppressed to Static by IMU-streak cap (video capped) then confirmed by majority vote |

---

## Dependencies

```
ultralytics==8.4.5
opencv-python==4.13.0
numpy==2.2.6
```

`yolov8n.pt` (~6 MB) auto-downloads to the working directory on first run;
cached on subsequent runs.

---

## Run Commands

```bash
# Full pipeline
python run_pipeline.py data/Dog_Video.mp4 data/collar_imu.csv --out timeline.json

# Synthetic self-tests (no data files needed)
python run_pipeline.py --selftest
```

---

## CPU Performance

YOLOv8n on CPU: 100–400 ms/frame depending on hardware. A 22-second clip at
10 analysis fps (~220 frames) takes roughly 30–90 seconds end to end.
Watermark mask build reads ~10 specific frames — negligible additional time.
All inference is CPU-only: `model.to("cpu")` is called at load time.

---

## Known Limitations

- Watermark masking requires at least 3 IMU-quiet windows to build a reference.
  If the dog is continuously active it is disabled with a printed warning.
- Timeline covers only the 0–12 s overlap between the 22 s video and 12 s IMU.
- Logistic thresholds (`motion_threshold`, `imu_threshold`) were tuned on this
  dataset; a different camera angle, collar fit, or dog breed may need re-tuning.
- Farnebäck flow adds ~20–40 ms/frame; reducing `analysis_fps` speeds things up
  if needed without changing any other logic.
