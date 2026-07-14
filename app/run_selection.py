"""
Runs the pipeline from raw video up through Groq's clip selection.
Video cutting, face-crop, and caption burning come later.

Usage:
    python -m app.run_selection /path/to/video.mp4
"""
import sys
from pathlib import Path

from . import config
from .util import get_logger
from .stage_audio import extract_audio, get_video_duration_sec
from .stage_transcribe import transcribe, load_transcript
from .stage_windows import build_windows, save_windows
from .stage_selection import select_best_moments

logger = get_logger("run_selection")


def run(video_path: Path):
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    job_work_dir = config.WORK_DIR / video_path.stem
    job_work_dir.mkdir(parents=True, exist_ok=True)

    duration = get_video_duration_sec(video_path)
    logger.info("Input video: %s (%.1f sec)", video_path, duration)

    logger.info("=== Stage 1-2: Extract + downsample audio ===")
    wav_path = extract_audio(video_path, job_work_dir)

    logger.info("=== Stage 3: Transcribe with whisper.cpp (word-level timestamps) ===")
    transcript_json_path = transcribe(wav_path, job_work_dir)
    words = load_transcript(transcript_json_path)
    logger.info("Transcript: %d words", len(words))

    logger.info("=== Stage 4: Build candidate windows ===")
    windows = build_windows(words)
    save_windows(windows, job_work_dir)
    for w in windows[:5]:
        logger.info("  window %d [%.1fs-%.1fs]: %s", w["window_id"], w["start"], w["end"], w["text"][:80])
    if len(windows) > 5:
        logger.info("  ... and %d more windows", len(windows) - 5)

    logger.info("=== Stage 5-6: Send to Groq for best-moment selection ===")
    selections_path = select_best_moments(windows, job_work_dir)

    logger.info("=== DONE ===")
    logger.info("Selections written to: %s", selections_path)
    return selections_path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m app.run_selection /path/to/video.mp4")
        sys.exit(1)
    run(Path(sys.argv[1]))
