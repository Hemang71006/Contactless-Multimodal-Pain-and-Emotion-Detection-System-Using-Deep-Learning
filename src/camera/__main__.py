"""Single-face webcam tracking. Run with python -m src.camera."""
import argparse
from collections import deque
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np


MODEL = Path(__file__).resolve().parents[2] / "trained_models" / "face_landmarker.task"
# MediaPipe mesh indices. Left and right refer to the subject.
REGIONS = {
    "Forehead": ((109, 10, 338, 337, 151, 108), (90, 225, 245)),
    "Right cheek": ((116, 117, 118, 101, 205, 50), (140, 230, 100)),
    "Left cheek": ((345, 346, 347, 330, 425, 280), (250, 185, 115)),
}
WINDOW = "Contactless | Face tracking"


def sample_regions(frame, points):
    """Return valid skin polygons and their mean RGB from the unmarked BGR image."""
    height, width = frame.shape[:2]
    samples = {}
    for name, (indices, _) in REGIONS.items():
        # Wrap the outer landmarks into a convex region of interest (ROI).
        polygon = cv2.convexHull(points[list(indices)])
        x, y, w, h = cv2.boundingRect(polygon)
        # Skip clipped or tiny regions to avoid averaging unreliable pixels.
        if x < 0 or y < 0 or x+w > width or y+h > height:
            continue
        if cv2.contourArea(polygon) < 64:
            continue
        # Shift the polygon into crop coordinates so only pixels inside the ROI count.
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, polygon - (x, y), 255)
        # OpenCV returns BGR. Store RGB for later pulse signal processing.
        b, g, r, _ = cv2.mean(frame[y:y+h, x:x+w], mask=mask)
        samples[name] = (polygon, (r, g, b))
    return samples


def track(frame, detector, timestamp_ms):
    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    faces = detector.detect_for_video(image, timestamp_ms).face_landmarks
    # Clear samples immediately when tracking is lost to avoid stale readings.
    if not faces:
        return None, {}
    h, w = frame.shape[:2]
    # Convert normalized MediaPipe coordinates to image pixels.
    points = np.array([(round(p.x*w), round(p.y*h)) for p in faces[0]], np.int32)
    return points, sample_regions(frame, points)


def overlay(frame, points, samples, fps, timestamp_ms):
    # Keep annotations separate from the original colour measurements.
    view = frame.copy()
    if points is not None:
        for x, y in points:
            cv2.circle(view, (int(x), int(y)), 1, (190, 198, 205), -1)
    for name, (polygon, _) in samples.items():
        cv2.polylines(view, [polygon], True, REGIONS[name][1], 2, cv2.LINE_AA)
    status = "No face" if points is None else f"Face tracked  |  {len(samples)}/3 regions"
    h, w = view.shape[:2]
    cv2.rectangle(view, (0, 0), (w, 34), (31, 25, 20), -1)
    cv2.putText(view, f"{status}    {fps:.1f} FPS    {timestamp_ms/1000:.1f}s",
                (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (240, 245, 245), 1, cv2.LINE_AA)
    cv2.rectangle(view, (0, h-32), (w, h), (31, 25, 20), -1)
    for i, (name, (_, color)) in enumerate(REGIONS.items()):
        label = name if name in samples else name + " --"
        cv2.putText(view, label, (12 + i*w//3, h-11), cv2.FONT_HERSHEY_SIMPLEX,
                    .46, color if name in samples else (150, 150, 150), 1, cv2.LINE_AA)
    return view


def open_detector():
    if not MODEL.is_file():
        raise RuntimeError("Missing face_landmarker.task. See README.md for setup.")
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_faces=1)
    return vision.FaceLandmarker.create_from_options(options)


def pulse_text(reading):
    if reading.status == "Good":
        return f"Pulse: {reading.bpm:.0f} BPM   |   Signal: Good"
    if reading.bpm is not None:
        return f"Est. ~{reading.bpm:.0f} BPM   |   Weak signal - low confidence"
    if reading.last_bpm is not None:
        return f"Last: {reading.last_bpm:.0f} BPM ({reading.age:.1f}s ago)   |   Weak signal"
    if reading.status == "Weak signal":
        return "Pulse: --   |   Weak signal - hold still, face camera"
    return f"Pulse: --   |   {reading.status}"


def pulse_banner(view, reading):
    """Use amber for uncertain or previous readings, green for fresh strong ones."""
    text = pulse_text(reading)
    colour = (120, 235, 170) if reading.status == "Good" else (120, 205, 245)
    output = cv2.copyMakeBorder(view, 0, 40, 0, 0, cv2.BORDER_CONSTANT, value=(31, 25, 20))
    scale = min(0.62, (view.shape[1] - 24) / cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0])
    cv2.putText(output, text, (12, view.shape[0] + 27), cv2.FONT_HERSHEY_SIMPLEX,
                scale, colour, 1, cv2.LINE_AA)
    return output


def run(index, check, pulse=False):
    tracker = None
    if pulse:
        from src.rppg.pulse import PulseTracker
        tracker = PulseTracker()
    with open_detector() as detector:
        # Try Windows DirectShow first, then let OpenCV choose a fallback backend.
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            if not camera.isOpened():
                camera.release()
                camera = cv2.VideoCapture(index)
            if not camera.isOpened():
                raise RuntimeError("Cannot open webcam. Check camera access or use --camera 1.")
            times = deque(maxlen=30)
            start = time.perf_counter_ns()
            previous = -1
            count = tracked = complete = 0
            while True:
                ok, frame = camera.read()
                now = time.perf_counter_ns()
                if not ok or frame is None:
                    raise RuntimeError("Camera frame unavailable. Check the camera and retry.")
                times.append(now)
                # N captured frames span N - 1 intervals in the rolling window.
                fps = (len(times)-1)*1e9 / max(1, now-times[0])
                # MediaPipe video mode requires strictly increasing millisecond timestamps.
                stamp = max(previous+1, (now-start)//1_000_000)
                previous = stamp
                points, samples = track(frame, detector, stamp)
                view = overlay(frame, points, samples, fps, stamp)
                if tracker is not None:
                    view = pulse_banner(view, tracker.update(stamp, samples))
                count += 1
                tracked += int(points is not None)
                complete += int(len(samples) == len(REGIONS))
                if check:
                    if count >= 60:
                        print(f"{count} frames | {fps:.1f} FPS | face: {tracked} | all regions: {complete}")
                        break
                    continue
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(1) & 255
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            camera.release()
            if not check:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pulse", action="store_true", help="Show experimental rPPG pulse estimates")
    modes.add_argument("--check", action="store_true", help="Process 60 frames without a preview")
    args = parser.parse_args()
    try:
        run(args.camera, args.check, args.pulse)
    except (RuntimeError, cv2.error) as error:
        parser.exit(1, f"Camera error: {error}\n")
