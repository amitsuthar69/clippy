"""
Stage 7c: Cut the selected window out of the source video and render it
to a 9:16 output using the crop path computed in stage_crop.py.

Approach: build a single ffmpeg filter chain that:
  1. Trims to [start_sec, end_sec] from the source (re-encoded, not
     stream-copied, because burning a moving crop requires decoding
     every frame anyway -- there's no "fast path" once smart-crop is
     involved).
  2. Applies a `crop` filter whose x/y position is driven by a
     piecewise-linear expression built from the crop path's keyframes,
     so the crop smoothly moves between detected face positions instead
     of jumping.
  3. Scales the cropped region to the final OUTPUT_WIDTH x OUTPUT_HEIGHT.

IMPORTANT (corrected after a real runtime failure): ffmpeg's crop filter
does NOT have an `eval` option, and its x/y expressions do NOT have
access to `t` (time in seconds) -- that's an easy filter to confuse with
others (e.g. overlay, smartblur) that DO expose `eval`/`t`. Checking
crop's actual source (libavfilter/vf_crop.c) shows its expression
variables are: in_w/iw, in_h/ih, out_w/ow, out_h/oh, x, y, n (frame
number), and a few others -- NOT t. x/y are re-evaluated every frame
regardless (this isn't togglable on crop, unlike on filters that have an
eval=init/frame option), but the expressions must be written in terms of
`n`, not `t`. So our keyframe interpolation is built using frame numbers
(keyframe_time_sec * fps) instead of raw seconds.

Caption burning (stage 8) happens as a SEPARATE ffmpeg pass on top of this
stage's output, not fused into one filter chain -- keeping them separate
means a caption-only re-render (e.g. tweaking font size) doesn't require
re-doing the crop/encode step, and vice versa.
"""
from pathlib import Path

from . import config
from .util import get_logger, run_cmd

logger = get_logger("stage_render")


def _build_crop_position_expr(keyframes: list[dict], axis: str, fps: float) -> str:
    """
    Build an ffmpeg expression string that piecewise-linearly interpolates
    crop_x or crop_y over frame number `n` (crop filter's actual per-frame
    variable -- NOT `t`, which crop does not expose).

    Keyframe times (seconds, from stage_crop.py) are converted to frame
    numbers here: frame_n = keyframe_time_sec * fps.

    ffmpeg doesn't have a native "lookup table" expression, so we build a
    nested if/else chain: for each consecutive pair of keyframes (n0,v0)
    and (n1,v1), if n is within [n0,n1), linearly interpolate; otherwise
    fall through to the next segment. The last keyframe's value is used
    as the default for any n past the final keyframe (clamped, not
    extrapolated).
    """
    key = "crop_x" if axis == "x" else "crop_y"

    frame_keyframes = [(kf["t"] * fps, kf[key]) for kf in keyframes]

    if len(frame_keyframes) == 1:
        return str(frame_keyframes[0][1])

    expr = str(frame_keyframes[-1][1])  # default/fallback: last keyframe's value
    for i in range(len(frame_keyframes) - 2, -1, -1):
        n0, v0 = frame_keyframes[i]
        n1, v1 = frame_keyframes[i + 1]
        if n1 == n0:
            continue
        slope = (v1 - v0) / (n1 - n0)
        interp = f"({v0}+({slope})*(n-{n0}))"
        expr = f"if(lt(n,{n1}),{interp},{expr})"

    return expr


def render_clip(
    source_video: Path,
    start_sec: float,
    end_sec: float,
    crop_path: dict,
    output_path: Path,
) -> Path:
    """
    Cuts [start_sec, end_sec] from source_video, applies the crop_path
    (from stage_crop.build_crop_path), scales to OUTPUT_WIDTH x
    OUTPUT_HEIGHT, and writes an H.264 MP4 to output_path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    crop_w = crop_path["crop_width_px"]
    crop_h = crop_path["crop_height_px"]
    keyframes = crop_path["keyframes"]

    # We need the source fps to convert keyframe seconds -> frame numbers.
    # Using config.OUTPUT_FPS here would be wrong: the crop filter runs
    # BEFORE the fps filter in our chain, so at the point crop evaluates
    # `n`, frames are still arriving at the SOURCE video's frame rate, not
    # the output's. Query the actual source fps instead of assuming.
    source_fps = _get_video_fps(source_video)

    x_expr = _build_crop_position_expr(keyframes, "x", source_fps)
    y_expr = _build_crop_position_expr(keyframes, "y", source_fps)

    # IMPORTANT (fixed after real output showed captions drifting out of
    # sync with speech): we previously always appended `fps={OUTPUT_FPS}`
    # to the filter chain unconditionally. If the source video's true frame
    # rate isn't EXACTLY OUTPUT_FPS (e.g. 29.97fps content, or anything
    # with non-constant frame timing -- both common for downloaded/recorded
    # footage), the fps filter has to insert or drop frames to force a
    # clean 30fps grid. That retiming shifts VIDEO frame timestamps, but
    # the AUDIO stream is encoded completely separately and is untouched by
    # it -- so video and audio (and therefore the burned-in .ass captions,
    # which are timed against the video's own clock) drift apart. The drift
    # isn't a fixed offset, which is why it can look like it "resyncs"
    # briefly before drifting again -- it depends on how far the source's
    # true frame timing differs from the clean 30fps grid at each point.
    #
    # Fix: only force the fps filter when the source's rate genuinely
    # differs from our target (within a small tolerance for float
    # comparison). If the source is already at OUTPUT_FPS, skip the filter
    # entirely rather than round-tripping through a no-op retime that can
    # still perturb timestamps.
    filters = [
        f"crop=w={crop_w}:h={crop_h}:x='{x_expr}':y='{y_expr}'",
        f"scale={config.OUTPUT_WIDTH}:{config.OUTPUT_HEIGHT}",
    ]
    if abs(source_fps - config.OUTPUT_FPS) > 0.01:
        filters.append(f"fps={config.OUTPUT_FPS}")
    filter_chain = ",".join(filters)

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_sec),
        "-to", str(end_sec),
        # -accurate_seek (default since ffmpeg 2.1, set explicitly rather
        # than relying on the default) makes ffmpeg discard decoded frames
        # before the exact seek point instead of snapping to the nearest
        # keyframe, which matters since we're seeking before -i for speed
        # but re-encoding (not stream-copying) for precision.
        "-accurate_seek",
        "-i", str(source_video),
        "-vf", filter_chain,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-c:a", "aac",
        "-b:a", "128k",
        # Rewrites any negative timestamps that can appear right after an
        # input-side seek to start cleanly at zero, which avoids a class of
        # av-sync issues distinct from the fps-filter one above but worth
        # guarding against in the same command.
        "-avoid_negative_ts", "make_zero",
        str(output_path),
    ]
    run_cmd(cmd, logger)

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg produced no output for clip at {output_path}")

    logger.info("Rendered clip: %s (%s)", output_path, crop_path["mode"])
    return output_path


def _get_video_fps(video_path: Path) -> float:
    """Query the source video's actual frame rate via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "csv=s=x:p=0",
        str(video_path),
    ]
    result = run_cmd(cmd, logger)
    # r_frame_rate is returned as a fraction like "30000/1001" or "30/1"
    fps_str = result.stdout.strip()
    if "/" in fps_str:
        num, denom = fps_str.split("/")
        return float(num) / float(denom)
    return float(fps_str)


def get_video_dimensions(video_path: Path) -> tuple[int, int]:
    """Returns (width, height) of the source video, needed to size the crop box correctly."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        str(video_path),
    ]
    result = run_cmd(cmd, logger)
    width_str, height_str = result.stdout.strip().split("x")
    return int(width_str), int(height_str)