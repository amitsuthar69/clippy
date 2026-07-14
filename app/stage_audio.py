"""
Stage 1-2: Extract audio from the source video and downsample it to
16kHz mono WAV, which is the exact format whisper.cpp expects.

We skip FLAC entirely -- WAV pipes straight into whisper.cpp with no
extra decode step, and disk space isn't a concern for a single audio track.
"""
from pathlib import Path

from . import config
from .util import get_logger, run_cmd, file_hash, stage_cache_key

logger = get_logger("stage_audio")


def extract_audio(video_path: Path, work_dir: Path) -> Path:
    """
    Extract mono 16kHz WAV audio from video_path.
    Returns the path to the resulting WAV file. Cached by content hash so
    re-running the pipeline on the same video doesn't re-extract audio.
    """
    video_hash = file_hash(video_path)
    cache_key = stage_cache_key(
        video_hash,
        "audio_extract",
        {"sr": config.AUDIO_SAMPLE_RATE, "ch": config.AUDIO_CHANNELS},
    )
    cached_wav = config.CACHE_DIR / f"{cache_key}.wav"

    if cached_wav.exists():
        logger.info("Cache hit for audio extraction: %s", cached_wav)
        return cached_wav

    work_dir.mkdir(parents=True, exist_ok=True)
    out_wav = work_dir / "audio_16k_mono.wav"

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",                                   # no video stream
        "-ar", str(config.AUDIO_SAMPLE_RATE),    # 16000 Hz
        "-ac", str(config.AUDIO_CHANNELS),       # mono
        "-c:a", "pcm_s16le",                     # raw PCM, what whisper.cpp wants
        str(out_wav),
    ]
    run_cmd(cmd, logger)

    if not out_wav.exists() or out_wav.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg produced no audio output for {video_path}")

    # Populate cache
    cached_wav.parent.mkdir(parents=True, exist_ok=True)
    out_wav.replace(cached_wav)
    logger.info("Audio extracted and cached at %s", cached_wav)
    return cached_wav


def get_video_duration_sec(video_path: Path) -> float:
    """Used later for sanity-checking cut timestamps against actual video length."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = run_cmd(cmd, logger)
    return float(result.stdout.strip())
