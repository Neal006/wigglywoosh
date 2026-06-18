#!/usr/bin/env python3
"""
Dog activity classifier: fuses YOLOv8n video detection + IMU collar data.
Output: JSON timeline at 2 Hz with timestamp_ms, activity, confidence.

Usage:
  python run_pipeline.py <video.mp4> <imu.csv> [--out timeline.json]
  python run_pipeline.py --selftest
"""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

CONFIG = {
    "analysis_fps": 10,          
    "output_hz": 2,              
    "motion_threshold": 0.10,    
    "imu_threshold": 0.12,       
    "logistic_k": 12,            
    "w_video": 0.45,             
    "w_imu": 0.55,               
    "imu_high": 0.80,            
    "low_det_conf": 0.20,        
    "gyro_weight": 0.30,         
    "gyro_scale": 80.0,          
    "flow_scale": 4.0,           
    "disp_scale": 5.0,           
    "bbox_blend": 0.55,          
    "dog_class": 16,             
    "yolo_conf": 0.25,           
    "imu_static_floor": 0.05,
    "wm_percentile": 90,
    "imu_quiet_streak_thr": 0.35, # P_imu below this counts as a quiet bin
    "imu_quiet_streak_n": 2,      # consecutive quiet bins before video_rel is capped
    "video_rel_cap": 0.15,        # video reliability ceiling when IMU streak is active
}


def _logistic(x: float, k: float, x0: float) -> float:
    return 1.0 / (1.0 + math.exp(-k * (x - x0)))


class WatermarkMask:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._mask = None   # uint8 H×W: 1 = animated pixel, 0 = valid

    def build(self, video_path: str, imu_ts, imu_accel) -> None:
        step_ms = 1000 // self.cfg["output_hz"]
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)

        quiet_frames = []
        t = 0
        while t < int(imu_ts[-1]) and len(quiet_frames) < 10:
            mask = (imu_ts >= t) & (imu_ts < t + step_ms)
            a = imu_accel[mask]
            if len(a) >= 2:
                dyn = a - a.mean(axis=0)
                if np.std(np.linalg.norm(dyn, axis=1)) < self.cfg["imu_static_floor"]:
                    frame_idx = int((t + step_ms // 2) / 1000.0 * fps)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, bgr = cap.read()
                    if ret:
                        quiet_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(float))
            t += step_ms
        cap.release()

        if len(quiet_frames) < 3:
            print("  WatermarkMask: too few quiet windows, masking disabled")
            return

        temporal_std = np.std(np.stack(quiet_frames, axis=0), axis=0)
        threshold = np.percentile(temporal_std, self.cfg["wm_percentile"])
        raw = (temporal_std > threshold).astype(np.uint8)
        self._mask = cv2.dilate(raw, np.ones((9, 9), np.uint8))
        pct = 100.0 * self._mask.mean()
        print(f"  WatermarkMask: {len(quiet_frames)} quiet frames, {pct:.1f}% of frame masked")

    def valid_flow_mean(self, mag2d, y1: int, x1: int) -> float:
        """Mean optical-flow magnitude excluding masked (watermark) pixels."""
        if self._mask is None or not mag2d.size:
            return float(mag2d.mean()) if mag2d.size else 0.0
        h, w = mag2d.shape
        roi = self._mask[y1:y1 + h, x1:x1 + w].astype(bool)
        valid = mag2d[~roi]
        return float(valid.mean()) if valid.size else 0.0

class VideoClassifier:
    def __init__(self, cfg: dict, wm_mask: WatermarkMask):
        from ultralytics import YOLO
        self.model = YOLO("yolov8n.pt")
        self.model.to("cpu")
        self.cfg = cfg
        self.wm = wm_mask

    def process(self, video_path: str) -> list[dict]:
        """Return per-sampled-frame dicts: ms, dog_seen, det_conf, P_video."""
        cap = cv2.VideoCapture(str(video_path))
        native_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_skip = max(1, round(native_fps / self.cfg["analysis_fps"]))
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        diag = math.sqrt(w * w + h * h)

        results = []
        prev_gray, prev_bbox = None, None
        idx = 0

        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            if idx % frame_skip == 0:
                ms = round(idx / native_fps * 1000)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                det = self.model(
                    bgr, classes=[self.cfg["dog_class"]],
                    conf=self.cfg["yolo_conf"], verbose=False
                )[0]
                boxes = det.boxes

                if len(boxes) == 0:
                    results.append({"ms": ms, "dog_seen": False, "det_conf": 0.0, "P_video": 0.35})
                    prev_gray, prev_bbox = gray, None
                else:
                    best = int(boxes.conf.argmax())
                    det_conf = float(boxes.conf[best])
                    bbox = boxes.xyxy[best].cpu().numpy().astype(int)
                    motion = 0.0
                    if prev_gray is not None and prev_bbox is not None:
                        motion = self._motion_score(prev_gray, gray, prev_bbox, bbox, diag)
                    P_video = _logistic(motion, self.cfg["logistic_k"], self.cfg["motion_threshold"])
                    results.append({"ms": ms, "dog_seen": True, "det_conf": det_conf, "P_video": P_video})
                    prev_gray, prev_bbox = gray, bbox
            idx += 1

        cap.release()
        return results

    def _motion_score(self, g0, g1, bb0, bb1, diag: float) -> float:
        cx0 = (bb0[0] + bb0[2]) / 2.0;  cy0 = (bb0[1] + bb0[3]) / 2.0
        cx1 = (bb1[0] + bb1[2]) / 2.0;  cy1 = (bb1[1] + bb1[3]) / 2.0
        disp = math.sqrt((cx1 - cx0) ** 2 + (cy1 - cy0) ** 2) / diag
        scaled_disp = min(1.0, disp * self.cfg["disp_scale"])

        x1 = max(0, min(bb0[0], bb1[0]));  y1 = max(0, min(bb0[1], bb1[1]))
        x2 = max(bb0[2], bb1[2]);           y2 = max(bb0[3], bb1[3])
        flow_norm = 0.0
        if x2 > x1 and y2 > y1:
            roi0 = g0[y1:y2, x1:x2];  roi1 = g1[y1:y2, x1:x2]
            if roi0.size > 0:
                flow = cv2.calcOpticalFlowFarneback(roi0, roi1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag2d = np.linalg.norm(flow, axis=2)
                # use only non-watermark pixels for the flow magnitude
                flow_mag = self.wm.valid_flow_mean(mag2d, y1, x1)
                flow_norm = min(1.0, flow_mag / self.cfg["flow_scale"])

        b = self.cfg["bbox_blend"]
        return b * scaled_disp + (1.0 - b) * flow_norm

class ImuClassifier:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def load(self, csv_path: str):
        """Parse CSV with auto-detected columns. Returns (ts_ms, accel Nx3, gyro Nx3|None)."""
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader if any(v.strip() for v in r.values())]
            fieldnames = reader.fieldnames or []

        def _col(*candidates):
            for c in candidates:
                for h in fieldnames:
                    if h.lower().strip() == c:
                        return h
            return None

        ts_col = _col("timestamp_ms", "timestamp", "time", "t")
        ax_col = _col("accel_x", "ax", "acc_x", "a_x")
        ay_col = _col("accel_y", "ay", "acc_y", "a_y")
        az_col = _col("accel_z", "az", "acc_z", "a_z")
        gx_col = _col("gyro_x", "gx", "g_x")
        gy_col = _col("gyro_y", "gy", "g_y")
        gz_col = _col("gyro_z", "gz", "g_z")

        ts_raw = np.array([float(r[ts_col]) for r in rows], dtype=float)
        accel  = np.array([[float(r[ax_col]), float(r[ay_col]), float(r[az_col])]
                           for r in rows], dtype=float)
        gyro = None
        if gx_col and gy_col and gz_col:
            gyro = np.array([[float(r[gx_col]), float(r[gy_col]), float(r[gz_col])]
                             for r in rows], dtype=float)

        if ts_raw[0] > 1e9:        ts_ms = ts_raw - ts_raw[0]   # unix epoch ms
        elif ts_raw[-1] < 500:     ts_ms = ts_raw * 1000.0      # seconds
        else:                      ts_ms = ts_raw - ts_raw[0]   # ms with offset

        for col in range(3):
            bad = ~np.isfinite(accel[:, col])
            if bad.any():
                xi = np.where(~bad)[0]
                accel[bad, col] = np.interp(np.where(bad)[0], xi, accel[~bad, col])

        return ts_ms, accel, gyro

    def classify_window(self, ts_ms, accel, gyro, t_start: float, t_end: float):
        """Return (P_imu_active, reliability) for a [t_start, t_end) ms window."""
        mask = (ts_ms >= t_start) & (ts_ms < t_end)
        a = accel[mask]
        if len(a) < 2:
            return 0.4, 0.2

        a_dyn = a - a.mean(axis=0)
        a_mag = np.linalg.norm(a_dyn, axis=1)
        intensity = float(np.std(a_mag))

        if gyro is not None:
            g = gyro[mask]
            if len(g) > 0:
                intensity += self.cfg["gyro_weight"] * float(np.mean(np.linalg.norm(g, axis=1))) \
                             / self.cfg["gyro_scale"]

        P = _logistic(intensity, self.cfg["logistic_k"], self.cfg["imu_threshold"])
        return P, max(P, 1.0 - P)

def _smooth_labels(timeline: list) -> list:
    """3-point majority vote: a lone outlier surrounded by the opposite label is flipped."""
    if len(timeline) < 3:
        return timeline
    result = [p.copy() for p in timeline]
    for i in range(1, len(timeline) - 1):
        window = [timeline[i - 1]["activity"], timeline[i]["activity"], timeline[i + 1]["activity"]]
        majority = "Active" if window.count("Active") >= 2 else "Static"
        if majority != timeline[i]["activity"]:
            result[i]["activity"] = majority
            # confidence reflects the smoothed-over uncertainty
            result[i]["confidence"] = round(1.0 - timeline[i]["confidence"], 4)
    return result


def fuse(video_frames: list, ts_ms, accel, gyro, imu_clf: ImuClassifier, cfg: dict) -> list:
    """Build 2 Hz timeline via reliability-weighted fusion with IMU override + label smoothing."""
    step_ms = 1000 // cfg["output_hz"]

    video_dur = max((f["ms"] for f in video_frames), default=0)
    imu_dur   = int(ts_ms[-1]) if len(ts_ms) else 0
    dur_ms    = min(video_dur, imu_dur)

    timeline = []
    imu_quiet_streak = 0
    t = 0
    while t <= dur_ms:
        t_end = t + step_ms

        bin_frames = [f for f in video_frames if t <= f["ms"] < t_end]
        if bin_frames:
            P_video   = float(np.mean([f["P_video"] for f in bin_frames]))
            seen      = [f for f in bin_frames if f["dog_seen"]]
            video_rel = float(np.mean([f["det_conf"] for f in seen])) if seen else cfg["low_det_conf"]
        else:
            P_video, video_rel = 0.35, cfg["low_det_conf"]

        P_imu, _ = imu_clf.classify_window(ts_ms, accel, gyro, t, t_end)

        # Accumulate consecutive IMU-quiet bins; cap video influence when streak is long enough
        imu_quiet_streak = imu_quiet_streak + 1 if P_imu < cfg["imu_quiet_streak_thr"] else 0
        if imu_quiet_streak >= cfg["imu_quiet_streak_n"]:
            video_rel = min(video_rel, cfg["video_rel_cap"])

        w_v = cfg["w_video"] * video_rel
        w_i = cfg["w_imu"] * 1.0
        P_active = (w_v * P_video + w_i * P_imu) / (w_v + w_i)

        # Guaranteed override: collar shaking, camera blind → trust collar
        if P_imu >= cfg["imu_high"] and P_video < 0.5:
            final = "Active"
        else:
            final = "Active" if P_active >= 0.5 else "Static"

        timeline.append({
            "timestamp_ms": t,
            "activity": final,
            "confidence": round(max(P_active, 1.0 - P_active), 4),
        })
        t += step_ms

    return _smooth_labels(timeline)

def write_timeline(timeline: list, out_path: str) -> None:
    Path(out_path).write_text(json.dumps(timeline, indent=2))
    print(f"Written {len(timeline)} points -> {out_path}")

def selftest(cfg: dict) -> None:
    print("Running self-tests...")
    imu_clf = ImuClassifier(cfg)
    rng     = np.random.default_rng(42)
    step_ms = 1000 // cfg["output_hz"]
    dur_ms  = 2000  # 5 output points (0..2000)

    ts = np.arange(0, dur_ms + step_ms, 10, dtype=float)

    spike_accel = rng.normal(0, 2.0, (len(ts), 3))
    spike_gyro  = rng.uniform(200, 400, (len(ts), 3))
    blind_video = [{"ms": ms, "dog_seen": False, "det_conf": 0.0, "P_video": 0.2}
                   for ms in range(0, dur_ms + 1, 100)]

    t1 = fuse(blind_video, ts, spike_accel, spike_gyro, imu_clf, cfg)
    assert all(p["activity"] == "Active" for p in t1), \
        f"Override test FAILED: {[p['activity'] for p in t1]}"

    for p in t1:
        assert set(p.keys()) == {"timestamp_ms", "activity", "confidence"}, f"Bad keys: {p.keys()}"
        assert isinstance(p["timestamp_ms"], int), "timestamp_ms not int"
        assert p["activity"] in ("Active", "Static"), f"Bad activity: {p['activity']}"
        assert 0.0 <= p["confidence"] <= 1.0, f"Confidence out of range: {p['confidence']}"

    ts_list  = [p["timestamp_ms"] for p in t1]
    assert ts_list == sorted(ts_list), "Timestamps not monotonic"
    spacings = set(ts_list[i + 1] - ts_list[i] for i in range(len(ts_list) - 1))
    assert spacings == {step_ms}, f"Non-uniform spacing: {spacings}"

    calm_ts    = np.arange(0, dur_ms + step_ms, 10, dtype=float)
    calm_accel = rng.normal(0, 0.008, (len(calm_ts), 3))
    calm_gyro  = rng.uniform(0, 1.5, (len(calm_ts), 3))
    calm_video = [{"ms": ms, "dog_seen": True, "det_conf": 0.92, "P_video": 0.10}
                  for ms in range(0, dur_ms + 1, 100)]

    t4 = fuse(calm_video, calm_ts, calm_accel, calm_gyro, imu_clf, cfg)
    assert all(p["activity"] == "Static" for p in t4), \
        f"Calm test FAILED: {[p['activity'] for p in t4]}"

    # All-static surrounding a single noisy Active bin → smoothed to Static
    spike_video = [{"ms": ms, "dog_seen": True, "det_conf": 0.92, "P_video": 0.10}
                   for ms in range(0, dur_ms + 1, 100)]
    # Inject one active bin at t=1000 by temporarily boosting P_video for those frames
    for f in spike_video:
        if 1000 <= f["ms"] < 1500:
            f["P_video"] = 0.95
    # But keep IMU calm throughout so the lone spike comes purely from video
    t5 = fuse(spike_video, calm_ts, calm_accel, calm_gyro, imu_clf, cfg)
    # After smoothing the lone spike (index 2) must be Static (neighbours are Static)
    assert t5[2]["activity"] == "Static", \
        f"Smoothing test FAILED: bin at 1000ms = {t5[2]['activity']}"

    print("All self-tests passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dog activity classifier — video + IMU fusion")
    parser.add_argument("video",    nargs="?", help="Path to dog video (MP4)")
    parser.add_argument("csv",      nargs="?", help="Path to collar IMU CSV")
    parser.add_argument("--out",    default="timeline.json", help="Output JSON path")
    parser.add_argument("--selftest", action="store_true", help="Run synthetic self-tests and exit")
    args = parser.parse_args()

    cfg = CONFIG

    if args.selftest:
        selftest(cfg)
        return

    if not args.video or not args.csv:
        parser.error("video and csv are required (or use --selftest)")

    print("Loading IMU data...")
    imu_clf = ImuClassifier(cfg)
    ts_ms, accel, gyro = imu_clf.load(args.csv)
    print(f"  {len(ts_ms)} samples, {ts_ms[-1]:.0f} ms, gyro={'yes' if gyro is not None else 'no'}")

    print("Building watermark mask from IMU-quiet frames...")
    wm_mask = WatermarkMask(cfg)
    wm_mask.build(args.video, ts_ms, accel)

    print("Processing video with YOLOv8n (CPU)...")
    vid_clf = VideoClassifier(cfg, wm_mask)
    video_frames = vid_clf.process(args.video)
    seen_count = sum(1 for f in video_frames if f["dog_seen"])
    print(f"  {len(video_frames)} frames analysed, dog detected in {seen_count}")

    print("Fusing streams...")
    timeline = fuse(video_frames, ts_ms, accel, gyro, imu_clf, cfg)

    write_timeline(timeline, args.out)


if __name__ == "__main__":
    main()
