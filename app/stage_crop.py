"""
Stage 7b: Turn the sparse per-sampled-frame face detections from
stage_face_detect.py into a smooth, continuous crop center path covering
the full duration of the clip.

Policy (as decided during setup):
- If a face is detected in at least MIN_FACE_COVERAGE_RATIO of sampled
  frames, treat this as a "face content" clip: use the face centers,
  linearly interpolated across gaps, then exponentially smoothed so the
  crop doesn't jitter frame-to-frame.
- Otherwise (no face, or too sparse/unreliable), fall back to a static
  center-crop for the entire clip. This covers B-roll, screen recordings,
  nature shots, etc., per what you described -- content that may or may
  not contain a person.
- This is an all-or-nothing decision PER CLIP, not per-frame: a clip
  doesn't flicker between face-tracking and center-crop mid-clip, which
  would look jarring. If a clip has faces for most of its duration but a
  brief gap (e.g. speaker turns away), that gap is bridged by
  interpolation, not by falling back.
"""
from pathlib import Path

from . import config
from .util import get_logger, save_json

logger = get_logger("stage_crop")

MIN_FACE_COVERAGE_RATIO = 0.3  # at least 30% of sampled frames need a face to trust tracking

# Hard cap on how many keyframes we ever hand to ffmpeg's crop filter expression.
# Each keyframe becomes a nested if() branch in the x/y expression string; with
# dense face detection (e.g. every 5th frame on a 30fps clip), a 20s clip can
# produce 100+ raw detections, which becomes a 100+-level-deep nested if()
# expression per axis. In practice this blows past ffmpeg's expression
# parser's ability to handle it and fails with a cryptic "Invalid argument" /
# "Failed to configure input pad" error -- this isn't a soft performance
# concern, it's a hard correctness limit we hit with real footage.
#
# Checked against ffmpeg's actual parser source (libavutil/eval.c): the
# Parser struct is initialized with stack_index=100, strongly suggesting a
# ~100-level recursion/stack depth ceiling in the expression parser. Since
# each `if(cond, then, else)` in our nested-ternary construction likely
# consumes more than one stack slot per level (the parser recurses into
# each of the three arguments), we stay well under that ceiling rather than
# cutting it close -- 25 keyframes (24 nesting levels) leaves comfortable
# margin while still producing a visually smooth crop path.
#
# We downsample to at most this many evenly-spaced keyframes AFTER
# smoothing, which keeps the crop motion smooth (smoothing already
# happened on the full-density signal) while keeping the emitted
# expression small and reliably parseable.
MAX_KEYFRAMES_FOR_FFMPEG = 25


def build_crop_path(
    detections: list[dict],
    clip_duration_sec: float,
    source_width: int,
    source_height: int,
) -> dict:
    """
    detections: output of stage_face_detect.detect_faces_in_clip()
    Returns: {
        "mode": "face_tracked" | "center_crop",
        "crop_width_px": int, "crop_height_px": int,   # fixed 9:16 crop box size in source pixels
        "keyframes": [{"t": float, "crop_x": int, "crop_y": int}, ...]  # top-left corner of crop box over time
    }
    keyframes are sparse (one per detection sample after smoothing); the
    caller (ffmpeg filter builder in stage_render.py) interpolates between
    them at render time via ffmpeg's own expression evaluation, OR we
    pre-expand to one entry per output frame -- see build_ffmpeg_crop_expr()
    below for how this gets consumed.
    """
    crop_width_px, crop_height_px = _compute_crop_box_size(source_width, source_height)

    total_sampled = _estimate_total_samples(clip_duration_sec)
    coverage_ratio = len(detections) / max(1, total_sampled)

    if not detections or coverage_ratio < MIN_FACE_COVERAGE_RATIO:
        logger.info(
            "Face coverage %.0f%% below threshold (%.0f%%) -- falling back to center-crop",
            coverage_ratio * 100, MIN_FACE_COVERAGE_RATIO * 100,
        )
        center_x = (source_width - crop_width_px) // 2
        center_y = (source_height - crop_height_px) // 2
        return {
            "mode": "center_crop",
            "crop_width_px": crop_width_px,
            "crop_height_px": crop_height_px,
            "keyframes": [
                {"t": 0.0, "crop_x": center_x, "crop_y": center_y},
                {"t": clip_duration_sec, "crop_x": center_x, "crop_y": center_y},
            ],
        }

    smoothed = _smooth_detections(detections)
    downsampled = _downsample_keyframes(smoothed, MAX_KEYFRAMES_FOR_FFMPEG)
    keyframes = []
    for d in downsampled:
        # Convert normalized face center to source-pixel crop box top-left,
        # clamped so the crop box never goes outside the source frame.
        face_cx_px = d["cx"] * source_width
        face_cy_px = d["cy"] * source_height
        crop_x = int(face_cx_px - crop_width_px / 2)
        crop_y = int(face_cy_px - crop_height_px / 2)
        crop_x = max(0, min(crop_x, source_width - crop_width_px))
        crop_y = max(0, min(crop_y, source_height - crop_height_px))
        keyframes.append({"t": d["t"], "crop_x": crop_x, "crop_y": crop_y})

    logger.info(
        "Face-tracked crop path built: %d keyframes (downsampled from %d smoothed detections), %.0f%% coverage",
        len(keyframes), len(smoothed), coverage_ratio * 100,
    )
    return {
        "mode": "face_tracked",
        "crop_width_px": crop_width_px,
        "crop_height_px": crop_height_px,
        "keyframes": keyframes,
    }


def _compute_crop_box_size(source_width: int, source_height: int) -> tuple[int, int]:
    """
    9:16 crop box, as large as possible within the source frame.
    If source is landscape (typical), height is the limiting dimension:
    crop_height = source_height, crop_width = source_height * 9/16.
    If that width exceeds source_width (e.g. very narrow source), fall
    back to width-limited sizing instead.
    """
    target_ratio = 9 / 16
    crop_height = source_height
    crop_width = int(crop_height * target_ratio)

    if crop_width > source_width:
        crop_width = source_width
        crop_height = int(crop_width / target_ratio)

    # Ensure even dimensions (required by most H.264 encoders)
    crop_width -= crop_width % 2
    crop_height -= crop_height % 2
    return crop_width, crop_height


def _estimate_total_samples(clip_duration_sec: float) -> int:
    """Rough expected sample count, assuming ~30fps source, used only for coverage ratio math."""
    assumed_fps = 30
    total_frames = clip_duration_sec * assumed_fps
    return max(1, int(total_frames / config.FACE_DETECT_EVERY_N_FRAMES))


def _smooth_detections(detections: list[dict]) -> list[dict]:
    """
    Exponential smoothing over the (already sparse) face center detections,
    to prevent the crop from jittering when the face position estimate
    wobbles slightly frame-to-frame. FACE_CROP_SMOOTHING (from config) is
    the smoothing factor: lower = smoother/slower to react, higher = snappier.
    """
    if not detections:
        return []

    alpha = config.FACE_CROP_SMOOTHING
    smoothed = [dict(detections[0])]

    for d in detections[1:]:
        prev = smoothed[-1]
        smoothed.append({
            "t": d["t"],
            "cx": alpha * d["cx"] + (1 - alpha) * prev["cx"],
            "cy": alpha * d["cy"] + (1 - alpha) * prev["cy"],
        })

    return smoothed


def _downsample_keyframes(smoothed: list[dict], max_keyframes: int) -> list[dict]:
    """
    Reduces a dense list of smoothed detections to at most max_keyframes,
    evenly spaced by index, ALWAYS including the first and last point
    (so the crop path still covers the clip's full start/end exactly).

    This runs AFTER smoothing, not before -- smoothing benefits from the
    full-density signal (more samples = better jitter reduction), while
    the ffmpeg expression only needs enough points to look smooth to the
    eye, which is a much lower bar than what's needed for correct
    detection-noise averaging.
    """
    if len(smoothed) <= max_keyframes:
        return smoothed

    if max_keyframes < 2:
        return [smoothed[0]]

    indices = [
        round(i * (len(smoothed) - 1) / (max_keyframes - 1))
        for i in range(max_keyframes)
    ]
    # Dedup in case rounding produces repeated indices for very short lists
    seen = set()
    result = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            result.append(smoothed[idx])
    return result


def save_crop_path(crop_path: dict, work_dir: Path, clip_id: str) -> Path:
    out_path = work_dir / f"crop_path_{clip_id}.json"
    save_json(out_path, crop_path)
    return out_path