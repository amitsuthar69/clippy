"""
Runs stages 7-8: takes the selections.json produced by run_selection.py
and, for each selected window, cuts+crops+captions it into a final 9:16
clip ready for upload.

Usage:
    python -m app.run_render /path/to/video.mp4
    (assumes run_selection.py has already been run on this same video --
    it reads selections.json and the cached word-level transcript from
    the same work_dir / cache that run_selection.py populated)
"""
import sys
from pathlib import Path

from . import config
from .util import get_logger, load_json, file_hash, stage_cache_key
from .stage_face_detect import detect_faces_in_clip
from .stage_crop import build_crop_path, save_crop_path
from .stage_render import render_clip, get_video_dimensions
from .stage_captions import generate_ass_for_clip, burn_captions

logger = get_logger("run_render")


def run(video_path: Path):
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    job_work_dir = config.WORK_DIR / video_path.stem
    selections_path = job_work_dir / "selections.json"
    if not selections_path.exists():
        raise FileNotFoundError(
            f"No selections.json found at {selections_path}. "
            f"Run `python -m app.run_selection {video_path}` first."
        )

    selections = load_json(selections_path)
    if not selections:
        logger.warning("selections.json is empty -- nothing to render")
        return []

    # Re-locate the cached word-level transcript. We recompute the same
    # cache key logic used in stage_transcribe.py / stage_audio.py rather
    # than re-running those stages, since this script assumes
    # run_selection.py already populated the cache for this exact video.
    video_hash = file_hash(video_path)
    audio_cache_key = stage_cache_key(
        video_hash, "audio_extract",
        {"sr": config.AUDIO_SAMPLE_RATE, "ch": config.AUDIO_CHANNELS},
    )
    cached_wav = config.CACHE_DIR / f"{audio_cache_key}.wav"
    if not cached_wav.exists():
        raise FileNotFoundError(
            f"Expected cached audio at {cached_wav} but it's missing. "
            f"Run `python -m app.run_selection {video_path}` first."
        )
    audio_hash = file_hash(cached_wav)
    transcript_cache_key = stage_cache_key(
        audio_hash, "transcribe",
        {"model": config.WHISPER_MODEL_NAME, "word_level": True},
    )
    cached_transcript = config.CACHE_DIR / f"{transcript_cache_key}.json"
    if not cached_transcript.exists():
        raise FileNotFoundError(
            f"Expected cached transcript at {cached_transcript} but it's missing. "
            f"Run `python -m app.run_selection {video_path}` first."
        )
    all_words = load_json(cached_transcript)["words"]

    source_width, source_height = get_video_dimensions(video_path)
    logger.info("Source video dimensions: %dx%d", source_width, source_height)

    output_paths = []
    for sel in selections:
        clip_id = f"clip_{sel['start_window_id']}_{sel['end_window_id']}"
        start_sec, end_sec = sel["start"], sel["end"]
        logger.info(
            "=== Rendering %s [%.1fs-%.1fs] (hook_score=%s) ===",
            clip_id, start_sec, end_sec, sel.get("hook_score"),
        )

        logger.info("--- Stage 7a: Face detection ---")
        detections = detect_faces_in_clip(video_path, start_sec, end_sec)

        logger.info("--- Stage 7b: Build crop path ---")
        crop_path = build_crop_path(
            detections,
            clip_duration_sec=end_sec - start_sec,
            source_width=source_width,
            source_height=source_height,
        )
        save_crop_path(crop_path, job_work_dir, clip_id)

        logger.info("--- Stage 7c: Render cropped clip ---")
        rough_output = job_work_dir / f"{clip_id}_cropped.mp4"
        render_clip(video_path, start_sec, end_sec, crop_path, rough_output)

        logger.info("--- Stage 8: Generate + burn captions ---")
        ass_path = job_work_dir / f"{clip_id}_captions.ass"
        generate_ass_for_clip(all_words, start_sec, end_sec, ass_path)

        final_output = config.OUTPUT_DIR / video_path.stem / f"{clip_id}.mp4"
        burn_captions(rough_output, ass_path, final_output)

        output_paths.append(final_output)
        logger.info("=== Done: %s ===", final_output)

    logger.info("=== ALL CLIPS RENDERED ===")
    for p in output_paths:
        logger.info("  %s", p)
    return output_paths


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m app.run_render /path/to/video.mp4")
        sys.exit(1)
    run(Path(sys.argv[1]))