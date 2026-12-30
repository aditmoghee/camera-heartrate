import argparse
import csv
import json
import math
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from final import (
    BUFFER_SEC,
    BPMTracker,
    clarity_label,
    compute_pulse_wave,
    estimate_bpm_pos,
)


def load_config(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def open_camera_with_fallback(preferred_index, video_path=None):
    if video_path:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")
        return cap, video_path

    candidates = [preferred_index]
    for idx in (0, 1, 2):
        if idx not in candidates:
            candidates.append(idx)

    for idx in candidates:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                try:
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                except Exception:
                    pass
                return cap, idx
            cap.release()

    raise RuntimeError(
        "No working webcam found. Check camera permissions or pass --video path/to/file.mp4."
    )


def wellness_zone(bpm):
    """Casual, non-medical heart-rate zone label."""
    if bpm is None:
        return None
    if bpm < 60:
        return "Low"
    if bpm <= 100:
        return "Calm"
    return "Elevated"


def baseline_status(bpm, baseline_bpm):
    if bpm is None or baseline_bpm is None:
        return None
    diff = bpm - baseline_bpm
    if abs(diff) <= 5.0:
        return "Near baseline"
    if diff <= 15.0:
        return "Slightly above"
    return "Higher than usual"


class FaceROITracker:
    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.smooth_box = None
        self.prev_center = None
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def reset(self):
        self.smooth_box = None
        self.prev_center = None

    def extract_rgb(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        if len(faces) == 0:
            return None, None, [], gray, False, False, False

        box = np.array(max(faces, key=lambda r: r[2] * r[3]), dtype=np.float64)
        cx = box[0] + box[2] * 0.5
        cy = box[1] + box[3] * 0.5
        motion_jump = False
        if self.prev_center is not None:
            dist = float(np.hypot(cx - self.prev_center[0], cy - self.prev_center[1]))
            motion_jump = dist > max(28.0, box[2] * 0.22)
        self.prev_center = (cx, cy)

        if self.smooth_box is None:
            self.smooth_box = box
        else:
            self.smooth_box = self.alpha * box + (1.0 - self.alpha) * self.smooth_box

        x, y, w, h = self.smooth_box.astype(int)
        H, W = frame.shape[:2]
        x, y = max(0, x), max(0, y)
        w, h = min(W - x, w), min(H - y, h)
        too_far = min(w, h) < int(min(W, H) * 0.24)

        # Backlighting / glare check: background luma much brighter than face luma
        face_gray = gray[y : y + h, x : x + w]
        mask = np.ones_like(gray, dtype=bool)
        mask[y : y + h, x : x + w] = False
        bg_mean = float(np.mean(gray[mask])) if np.any(mask) else float(np.mean(gray))
        face_mean = float(np.mean(face_gray)) if face_gray.size > 0 else bg_mean
        backlit = (bg_mean - face_mean) > 45.0 and bg_mean > 140.0

        patches = [
            (x + int(0.35 * w), y + int(0.15 * h), int(0.30 * w), int(0.20 * h)),
            (x + int(0.18 * w), y + int(0.52 * h), int(0.18 * w), int(0.16 * h)),
            (x + int(0.64 * w), y + int(0.52 * h), int(0.18 * w), int(0.16 * h)),
        ]

        rgb_samples = []
        drawn = []
        for rx, ry, rw, rh in patches:
            rx, ry = max(0, rx), max(0, ry)
            rw, rh = min(W - rx, rw), min(H - ry, rh)
            roi = frame[ry : ry + rh, rx : rx + rw]
            if roi.size > 0:
                mean_bgr = roi.mean(axis=(0, 1))
                rgb_samples.append((mean_bgr[2], mean_bgr[1], mean_bgr[0]))
                drawn.append((rx, ry, rw, rh))

        if not rgb_samples:
            return (x, y, w, h), None, [], gray, too_far, motion_jump, backlit
        return (x, y, w, h), np.mean(rgb_samples, axis=0), drawn, gray, too_far, motion_jump, backlit


class CSVSessionLogger:
    def __init__(self, path, enabled=True):
        self.path = path if enabled else None
        self.file = None
        self.writer = None
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            self.file = open(self.path, "w", newline="", encoding="utf-8")
            self.writer = csv.writer(self.file)
            self.writer.writerow(["timestamp", "bpm_raw", "bpm_smooth", "zone", "r", "g", "b", "mode"])

    def log(self, ts, bpm_raw, bpm_smooth, rgb, mode):
        if not self.writer or rgb is None:
            return
        r, g, b = rgb
        zone = wellness_zone(bpm_smooth) or ""
        self.writer.writerow([
            f"{ts:.3f}",
            "" if bpm_raw is None else f"{bpm_raw:.2f}",
            "" if bpm_smooth is None else f"{bpm_smooth:.2f}",
            zone,
            f"{r:.2f}",
            f"{g:.2f}",
            f"{b:.2f}",
            mode,
        ])

    def flush(self):
        if self.file:
            self.file.flush()

    def close(self):
        if self.file:
            self.file.close()


class SessionStats:
    def __init__(self, mode_label, baseline_bpm=None):
        self.mode_label = mode_label
        self.baseline_bpm = baseline_bpm
        self.start = time.monotonic()
        self.samples = 0
        self.bpms = []

    def record(self, bpm_smooth):
        self.samples += 1
        if bpm_smooth is not None:
            self.bpms.append(float(bpm_smooth))

    def summary_dict(self):
        elapsed = round(time.monotonic() - self.start, 1)
        if self.bpms:
            avg = float(np.mean(self.bpms))
            return {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "mode": self.mode_label,
                "duration_sec": elapsed,
                "readings_checked": self.samples,
                "avg_bpm": round(avg, 1),
                "typical_bpm": round(float(np.median(self.bpms)), 1),
                "lowest_bpm": round(float(np.min(self.bpms)), 1),
                "highest_bpm": round(float(np.max(self.bpms)), 1),
                "zone": wellness_zone(avg),
                "baseline_bpm": None if self.baseline_bpm is None else round(self.baseline_bpm, 1),
                "baseline_status": baseline_status(avg, self.baseline_bpm),
                "note": "Casual wellness display only, not medical advice.",
            }
        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": self.mode_label,
            "duration_sec": elapsed,
            "readings_checked": self.samples,
            "avg_bpm": None,
            "typical_bpm": None,
            "lowest_bpm": None,
            "highest_bpm": None,
            "zone": None,
            "baseline_bpm": None if self.baseline_bpm is None else round(self.baseline_bpm, 1),
            "baseline_status": None,
            "note": "Casual wellness display only, not medical advice.",
        }

    def build_lines(self):
        d = self.summary_dict()
        lines = [
            "Session Summary",
            f"Duration: {d['duration_sec']}s | Readings checked: {d['readings_checked']}",
        ]
        if d["avg_bpm"] is not None:
            line = (
                f"Heart rate (smoothed) -> avg: {d['avg_bpm']:.1f} ({d['zone']}), "
                f"typical: {d['typical_bpm']:.1f}, "
                f"lowest: {d['lowest_bpm']:.1f}, highest: {d['highest_bpm']:.1f}"
            )
            if d["baseline_status"]:
                line += f" | {d['baseline_status']} (base {d['baseline_bpm']:.0f})"
            lines.append(line)
        else:
            lines.append("Heart rate (smoothed) -> no steady reading yet")
        lines.append(f"Note: {d['note']}")
        return lines

    def print_summary(self):
        lines = self.build_lines()
        print("\n--- " + lines[0] + " ---")
        for line in lines[1:]:
            print(line)

    def write_report(self, path):
        if not path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.build_lines()) + "\n")

    def write_json(self, path):
        if not path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.summary_dict(), f, indent=2)

    def append_history(self, path, report_path=None):
        if not path:
            return
        d = self.summary_dict()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        exists = os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow([
                    "timestamp", "mode", "duration_sec", "avg_bpm",
                    "typical_bpm", "zone", "baseline_bpm", "report_path",
                ])
            writer.writerow([
                d["timestamp"],
                d["mode"],
                d["duration_sec"],
                "" if d["avg_bpm"] is None else d["avg_bpm"],
                "" if d["typical_bpm"] is None else d["typical_bpm"],
                d["zone"] or "",
                "" if d["baseline_bpm"] is None else d["baseline_bpm"],
                report_path or "",
            ])


def save_snapshot(frame, out_dir="snapshots"):
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"check_{stamp}.png")
    cv2.imwrite(path, frame)
    return path


def export_bundle(frame, logger, stats, export_dir="exports"):
    logger.flush()
    os.makedirs(export_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(export_dir, f"export_{stamp}")
    json_path = base + ".json"
    txt_path = base + ".txt"
    png_path = base + ".png"

    stats.write_json(json_path)
    stats.write_report(txt_path)
    cv2.imwrite(png_path, frame)
    return base


def draw_beat_dot(frame, bpm_smooth, wall_now):
    if bpm_smooth is None or bpm_smooth <= 0:
        return
    freq = bpm_smooth / 60.0
    pulse = 0.5 + 0.5 * math.sin(2.0 * math.pi * freq * wall_now)
    radius = int(5 + 5 * (pulse ** 2))
    center = (28, 30)
    cv2.circle(frame, center, radius + 3, (25, 25, 25), -1)
    cv2.circle(frame, center, radius, (80, 240, 150), -1)


def draw_hud(
    frame,
    bpm_smooth,
    fill_ratio,
    mode,
    paused,
    auto_paused,
    privacy_mode,
    low_light,
    too_far,
    moving,
    backlit,
    face_present,
    clarity_text,
    baseline_text,
    wall_now,
    remaining_sec=None,
    notice_text=None,
    show_wave=False,
    wave=None,
):
    h, w = frame.shape[:2]
    bar_h = 46
    panel_h = bar_h + (84 if show_wave else 0)
    y0 = max(0, h - panel_h)
    cv2.rectangle(frame, (0, y0), (w, h), (18, 18, 18), -1)

    draw_beat_dot(frame, bpm_smooth, wall_now)

    if show_wave:
        gy0 = y0 + 8
        gh = 68
        gw = max(180, w - 28)
        cv2.rectangle(frame, (14, gy0), (14 + gw, gy0 + gh), (40, 40, 40), 1)
        cv2.putText(frame, "Pulse wave", (20, gy0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1)
        if wave is not None and len(wave) > 1:
            mid_y = gy0 + gh // 2
            xs = np.linspace(14, 14 + gw, len(wave))
            ys = mid_y - np.clip(wave, -1.0, 1.0) * (gh * 0.4)
            pts = np.column_stack([xs, ys]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [pts], False, (80, 240, 160), 2)

    base_y = h - 16
    if bpm_smooth is not None:
        zone = wellness_zone(bpm_smooth)
        parts = [f"{bpm_smooth:.0f} BPM", zone]
        if clarity_text:
            parts.append(f"[{clarity_text}]")
        if baseline_text:
            parts.append(f"({baseline_text})")
        text = "  ".join(parts)
        color = (90, 240, 140) if zone == "Calm" else ((90, 210, 255) if zone == "Low" else (60, 150, 255))
    else:
        if auto_paused:
            text = "Auto-paused (away)"
        elif not face_present and mode != "demo":
            text = "Face not found"
        else:
            text = "Checking pulse..."
        color = (220, 220, 220)

    cv2.putText(frame, text, (14, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

    # Reading progress bar
    px, py, pw, ph = 395, h - 28, 85, 11
    if px + pw < w - 220:
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), (70, 70, 70), 1)
        cv2.rectangle(
            frame,
            (px, py),
            (px + int(pw * np.clip(fill_ratio, 0.0, 1.0)), py + ph),
            (60, 200, 120),
            -1,
        )

    flags = []
    if privacy_mode:
        flags.append("NO-SAVE")
    if paused:
        flags.append("PAUSED")
    elif auto_paused:
        flags.append("AWAY")
    elif mode == "demo":
        flags.append("DEMO")
    if remaining_sec is not None:
        flags.append(f"{max(0, int(np.ceil(remaining_sec)))}s")

    if flags:
        cv2.putText(frame, "  ".join(flags), (w - 235, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 2)

    nudge = None
    if notice_text:
        nudge = notice_text
    elif mode != "demo":
        if low_light:
            nudge = "TOO DARK"
        elif backlit:
            nudge = "BRIGHT BACKLIGHT"
        elif too_far:
            nudge = "MOVE CLOSER"
        elif moving:
            nudge = "HOLD STILL"

    if nudge:
        cv2.putText(frame, nudge, (w - 225, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 140, 255), 2)

    cv2.putText(
        frame,
        "[b] base  [e] export  [h] wave  [c] snap  [p]ause  [r]estart  [q]uit",
        (w - 455, h - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (165, 165, 165),
        1,
    )


def main():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default="config.json")
    pre_args, _ = pre_parser.parse_known_args()
    cfg = load_config(pre_args.config)

    parser = argparse.ArgumentParser(description="Webcam Heart Rate Monitor")
    parser.add_argument("--config", type=str, default="config.json", help="Optional JSON config file")
    parser.add_argument("--camera", type=int, default=cfg.get("camera", 0), help="Preferred webcam index")
    parser.add_argument("--video", type=str, default=None, help="Optional video file to replay")
    parser.add_argument("--demo", action="store_true", help="Start with a simulated test pulse")
    parser.add_argument("--log", type=str, default=None, help="Optional CSV output path")
    parser.add_argument("--report", type=str, default=None, help="Optional plain-text summary path")
    parser.add_argument("--json", dest="json_out", type=str, default=None, help="Optional JSON summary path")
    parser.add_argument("--history", type=str, default=cfg.get("history_file", "logs/history.csv"), help="Session history CSV")
    parser.add_argument("--snapshots", type=str, default=cfg.get("snapshot_dir", "snapshots"), help="Snapshot folder")
    parser.add_argument("--exports", type=str, default=cfg.get("export_dir", "exports"), help="Manual export folder")
    parser.add_argument("--no-save", action="store_true", help="Disable writing CSV, report, JSON, exports, and history")
    parser.add_argument("--duration", type=float, default=cfg.get("duration"), help="Optional countdown timer in seconds")
    parser.add_argument("--buffer-sec", type=float, default=cfg.get("buffer_sec", BUFFER_SEC), help="Sample window in seconds")
    parser.add_argument("--min-clarity", type=float, default=cfg.get("min_clarity", 3.0), help="Internal signal clarity gate")
    parser.add_argument("--wave", action="store_true", help="Show pulse wave on startup")
    args = parser.parse_args()

    buffer_sec = float(args.buffer_sec)
    cap, active_source = open_camera_with_fallback(args.camera, args.video)

    tracker = BPMTracker(history_len=9, min_bpm=45.0, max_bpm=180.0, max_jump=15.0)
    roi_tracker = FaceROITracker(alpha=0.35)
    mode_label = "demo" if args.demo else f"camera:{active_source}"
    logger = CSVSessionLogger(args.log, enabled=not args.no_save)

    rgb_buffer = deque()
    ts_buffer = deque()

    demo_mode = args.demo
    show_wave = args.wave
    paused = False
    auto_paused = False
    baseline_bpm = None
    baseline_samples = []

    start_time = time.monotonic()
    last_face_seen = start_time
    last_frame = None
    bpm_smooth = None
    clarity_text = None
    pulse_wave = None
    notice_text = None
    notice_until = 0.0
    stats = SessionStats(mode_label=mode_label, baseline_bpm=None)

    try:
        while True:
            wall_now = time.monotonic()
            elapsed = wall_now - start_time
            remaining = (args.duration - elapsed) if args.duration is not None else None
            if remaining is not None and remaining <= 0:
                break

            if not paused:
                ok, frame = cap.read()
                if not ok:
                    if args.video:
                        break
                    continue
                last_frame = frame

            if last_frame is None:
                continue

            display = last_frame.copy()
            now = elapsed

            low_light = False
            too_far = False
            moving = False
            backlit = False
            face_present = True

            if not paused:
                if demo_mode:
                    auto_paused = False
                    pulse = 1.0 + 0.015 * np.sin(2 * np.pi * (72.0 / 60.0) * now)
                    rgb = np.array([180.0 * pulse, 140.0 * pulse, 120.0 * pulse])
                    rgb_buffer.append(rgb)
                    ts_buffer.append(now)
                else:
                    box, rgb, patches, gray, too_far, moving, backlit = roi_tracker.extract_rgb(last_frame)
                    low_light = float(np.mean(gray)) < 55.0

                    if box is not None and rgb is not None:
                        face_present = True
                        auto_paused = False
                        last_face_seen = now
                        x, y, w, h = box
                        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 220, 120), 2)
                        if show_wave:
                            for rx, ry, rw, rh in patches:
                                cv2.rectangle(display, (rx, ry), (rx + rw, ry + rh), (255, 200, 0), 1)
                        if not moving:
                            rgb_buffer.append(rgb)
                            ts_buffer.append(now)
                    else:
                        face_present = False
                        away_sec = now - last_face_seen
                        if away_sec > 3.0:
                            auto_paused = True
                        if away_sec > 1.0:
                            rgb_buffer.clear()
                            ts_buffer.clear()
                            roi_tracker.reset()
                            tracker.reset()
                            bpm_smooth = None
                            clarity_text = None
                            pulse_wave = None

                while ts_buffer and (now - ts_buffer[0]) > buffer_sec:
                    ts_buffer.popleft()
                    rgb_buffer.popleft()

                bpm_raw = None
                if not auto_paused and len(ts_buffer) >= 30 and (ts_buffer[-1] - ts_buffer[0]) >= min(6.0, buffer_sec * 0.75):
                    bpm_raw, clarity = estimate_bpm_pos(np.array(rgb_buffer), np.array(ts_buffer))
                    bpm_smooth = tracker.update(bpm_raw, clarity, min_clarity=args.min_clarity)
                    clarity_text = clarity_label(clarity)
                    stats.record(bpm_smooth)
                    if baseline_bpm is None and bpm_smooth is not None:
                        baseline_samples.append(bpm_smooth)
                        if len(baseline_samples) >= 20:
                            baseline_bpm = float(np.median(baseline_samples))
                            stats.baseline_bpm = baseline_bpm
                    if show_wave:
                        pulse_wave = compute_pulse_wave(np.array(rgb_buffer), np.array(ts_buffer))

                if not auto_paused:
                    mode_str = "demo" if demo_mode else "camera"
                    logger.log(
                        now,
                        bpm_raw,
                        bpm_smooth,
                        rgb_buffer[-1] if rgb_buffer else None,
                        mode_str,
                    )

            span = (ts_buffer[-1] - ts_buffer[0]) if len(ts_buffer) >= 2 else 0.0
            fill_ratio = span / buffer_sec if buffer_sec > 0 else 0.0
            mode_str = "demo" if demo_mode else "camera"
            active_notice = notice_text if wall_now < notice_until else None

            draw_hud(
                display,
                bpm_smooth=bpm_smooth,
                fill_ratio=fill_ratio,
                mode=mode_str,
                paused=paused,
                auto_paused=auto_paused,
                privacy_mode=args.no_save,
                low_light=low_light,
                too_far=too_far,
                moving=moving,
                backlit=backlit,
                face_present=face_present,
                clarity_text=clarity_text,
                baseline_text=baseline_status(bpm_smooth, baseline_bpm),
                wall_now=wall_now,
                remaining_sec=remaining,
                notice_text=active_notice,
                show_wave=show_wave,
                wave=pulse_wave,
            )

            cv2.imshow("Heart Rate Monitor", display)
            key = cv2.waitKey(1 if not args.video else 25) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("e"):
                if args.no_save:
                    notice_text = "NO-SAVE ACTIVE"
                else:
                    bundle_base = export_bundle(display, logger, stats, export_dir=args.exports)
                    notice_text = f"EXPORTED {os.path.basename(bundle_base)}"
                notice_until = time.monotonic() + 2.0
            elif key == ord("b"):
                if bpm_smooth is not None:
                    baseline_bpm = float(bpm_smooth)
                    stats.baseline_bpm = baseline_bpm
                    notice_text = f"BASE SET {baseline_bpm:.0f}"
                    notice_until = time.monotonic() + 2.0
            elif key == ord("h"):
                show_wave = not show_wave
            elif key == ord("c"):
                snap_path = save_snapshot(display, out_dir=args.snapshots)
                notice_text = f"SAVED {os.path.basename(snap_path)}"
                notice_until = time.monotonic() + 2.0
            elif key == ord("p"):
                paused = not paused
            elif key == ord("r"):
                rgb_buffer.clear()
                ts_buffer.clear()
                roi_tracker.reset()
                tracker.reset()
                bpm_smooth = None
                clarity_text = None
                pulse_wave = None
                auto_paused = False
            elif key == ord("d"):
                demo_mode = not demo_mode
                mode_label = "demo" if demo_mode else f"camera:{active_source}"
                stats.mode_label = mode_label
                rgb_buffer.clear()
                ts_buffer.clear()
                tracker.reset()
                bpm_smooth = None
                clarity_text = None
                pulse_wave = None
                auto_paused = False
    finally:
        cap.release()
        logger.close()
        stats.print_summary()
        if not args.no_save:
            stats.write_report(args.report)
            stats.write_json(args.json_out)
            stats.append_history(args.history, report_path=args.report)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()