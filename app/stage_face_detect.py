"""
Stage 7a: Detect the largest face per sampled frame using MediaPipe's
Tasks API (mp.tasks.vision.FaceDetector), NOT the legacy
mp.solutions.face_detection API, which Google has moved to
"MediaPipe Legacy Solutions" in favor of the Tasks API.

We sample every FACE_DETECT_EVERY_N_FRAMES frames (not every frame) to
keep this cheap -- BlazeFace itself is fast (~70-200fps on CPU per
published benchmarks), so the real cost here is decoding frames via
OpenCV, not the inference itself.

Output: a sparse list of (timestamp_sec, face_center_x_normalized,
face_center_y_normalized, face_width_normalized, face_height_normalized)
or None for frames where no face was found. Interpolation and smoothing
of this sparse signal happens in stage_crop.py, not here -- this module's
only job is raw per-sampled-frame detection.
"""
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

from . import config
from .util import get_logger

logger = get_logger("stage_face_detect")

# Google's official hosted model for MediaPipe's Tasks-based Face Detector.
# "short_range" model is optimized for faces close to camera (talking-head
# style content, which is our primary use case per what you described).
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
_MODEL_PATH = config.FACE_MODELS_DIR / "blaze_face_short_range.tflite"


def _ensure_model_downloaded() -> Path:
    if _MODEL_PATH.exists():
        return _MODEL_PATH
    _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MediaPipe face detector model to %s", _MODEL_PATH)
    urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    if not _MODEL_PATH.exists() or _MODEL_PATH.stat().st_size == 0:
        raise RuntimeError(f"Failed to download face detector model to {_MODEL_PATH}")
    return _MODEL_PATH


def detect_faces_in_clip(video_path: Path, start_sec: float, end_sec: float) -> list[dict]:
    """
    Runs face detection on sampled frames within [start_sec, end_sec] of
    video_path. Returns a list of per-sampled-frame detections:
        [{"t": float_sec_relative_to_clip_start, "cx": float, "cy": float,
          "w": float, "h": float}, ...]
    cx/cy/w/h are normalized [0.0, 1.0] relative to frame dimensions.
    Frames with no detected face are simply omitted from the list (the
    caller/stage_crop.py handles gaps via interpolation).

    Only the LARGEST detected face per frame is kept, per the "largest
    face wins" policy -- no active-speaker detection.
    """
    model_path = _ensure_model_downloaded()

    BaseOptions = mp.tasks.BaseOptions
    FaceDetector = mp.tasks.vision.FaceDetector
    FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.VIDEO,
        min_detection_confidence=0.5,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_frame = int(start_sec * fps)
    end_frame = int(end_sec * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    detections = []
    frame_idx = start_frame

    with FaceDetector.create_from_options(options) as detector:
        while frame_idx < end_frame:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if (frame_idx - start_frame) % config.FACE_DETECT_EVERY_N_FRAMES == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                # Timestamp must be monotonically increasing in ms for VIDEO mode.
                timestamp_ms = int((frame_idx / fps) * 1000)
                result = detector.detect_for_video(mp_image, timestamp_ms)

                if result.detections:
                    largest = max(
                        result.detections,
                        key=lambda d: d.bounding_box.width * d.bounding_box.height,
                    )
                    bbox = largest.bounding_box
                    frame_h, frame_w = frame_bgr.shape[:2]
                    cx = (bbox.origin_x + bbox.width / 2) / frame_w
                    cy = (bbox.origin_y + bbox.height / 2) / frame_h
                    w = bbox.width / frame_w
                    h = bbox.height / frame_h
                    detections.append({
                        "t": round((frame_idx - start_frame) / fps, 3),
                        "cx": round(cx, 4),
                        "cy": round(cy, 4),
                        "w": round(w, 4),
                        "h": round(h, 4),
                    })

            frame_idx += 1

    cap.release()
    logger.info(
        "Face detection on clip [%.1fs-%.1fs]: %d/%d sampled frames had a face",
        start_sec, end_sec,
        len(detections),
        max(1, (end_frame - start_frame) // config.FACE_DETECT_EVERY_N_FRAMES),
    )
    return detections
