"""
Stage 3: Transcribe the extracted WAV with whisper.cpp's CLI binary,
requesting word-level timestamps via --max-len 1.

whisper.cpp's CLI, when given -oj (output json) plus -ml 1, emits a JSON
file with one entry per WORD (not per segment), each with its own start/end
timestamp. We keep this full-resolution transcript cached on disk -- it's
needed later, at the caption-burning stage, to build karaoke-style .ass
subtitles. It is NOT sent to Groq as-is (see stage_windows.py for that).

LANGUAGE SUPPORT (added after Hindi transcription came back empty/wrong):
Two separate things both have to be true for non-English transcription to
work at all:
  1. The loaded MODEL must be multilingual. Per whisper.cpp's own model
     README: "Models are multilingual unless the model name includes .en."
     WHISPER_MODEL_NAME="small.en" (our original default) is EXPLICITLY
     English-only -- no flag or config can make an .en model transcribe
     Hindi, it was never trained on anything else. Use "small" (no .en
     suffix) or larger for multilingual support.
  2. whisper.cpp must be told which language to expect via -l. Without a
     -l flag, behavior falls back to auto-detection, which is unreliable
     on short/noisy clips and, per real-world reports, can cause Hindi
     speech to be transliterated into Latin script or misdetected as a
     different language entirely rather than transcribed in Devanagari.
     Passing -l hi explicitly makes this far more reliable than -l auto.
"""
import json
from pathlib import Path

from . import config
from .util import get_logger, run_cmd, file_hash, stage_cache_key, load_json

logger = get_logger("stage_transcribe")


def transcribe(wav_path: Path, work_dir: Path) -> Path:
    """
    Run whisper.cpp on wav_path with word-level timestamps.
    Returns path to the resulting word-level JSON transcript.
    """
    if not config.WHISPER_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Whisper model not found at {config.WHISPER_MODEL_PATH}. "
            f"Make sure it was downloaded during the Docker build "
            f"(see download instructions in the Dockerfile)."
        )

    if config.WHISPER_MODEL_NAME.endswith(".en") and config.WHISPER_LANGUAGE != "en":
        raise RuntimeError(
            f"WHISPER_MODEL_NAME='{config.WHISPER_MODEL_NAME}' is an English-only model "
            f"(models ending in .en are trained ONLY on English audio -- this is a hard "
            f"limitation of the model itself, not a config flag), but WHISPER_LANGUAGE="
            f"'{config.WHISPER_LANGUAGE}' was requested. Switch WHISPER_MODEL_NAME to a "
            f"multilingual model (e.g. 'small', 'medium', 'large-v3' -- no .en suffix) "
            f"to transcribe non-English audio."
        )

    audio_hash = file_hash(wav_path)
    cache_key = stage_cache_key(
        audio_hash,
        "transcribe",
        {"model": config.WHISPER_MODEL_NAME, "word_level": True, "language": config.WHISPER_LANGUAGE},
    )
    cached_json = config.CACHE_DIR / f"{cache_key}.json"

    if cached_json.exists():
        logger.info("Cache hit for transcription: %s", cached_json)
        return cached_json

    work_dir.mkdir(parents=True, exist_ok=True)
    # whisper.cpp writes <output_prefix>.json when -oj is passed
    output_prefix = work_dir / "transcript"

    cmd = [
        config.WHISPER_BIN,
        "-m", str(config.WHISPER_MODEL_PATH),
        "-f", str(wav_path),
        "-oj",                                    # output JSON
        "-of", str(output_prefix),                # output file prefix (no extension)
        "-ml", "1",                                # max segment length = 1 word -> word-level timestamps
        "-l", config.WHISPER_LANGUAGE,             # explicit language, NOT "auto" -- see module docstring
        "-t", str(config.WHISPER_THREADS),
        "-nt",                                     # no timestamps printed to stdout (we only care about the JSON file)
    ]
    run_cmd(cmd, logger)

    produced_json = Path(f"{output_prefix}.json")
    if not produced_json.exists():
        raise RuntimeError(
            f"whisper.cpp did not produce expected output at {produced_json}. "
            f"Check that your whisper.cpp build supports -oj and -ml flags."
        )

    # Normalize whisper.cpp's raw JSON into a simpler flat word list before caching,
    # so downstream code doesn't need to know whisper.cpp's schema.
    normalized = _normalize_whisper_json(produced_json)
    cached_json.parent.mkdir(parents=True, exist_ok=True)
    with open(cached_json, "w") as f:
        json.dump(normalized, f, indent=2)

    logger.info("Transcription complete, %d words, cached at %s", len(normalized["words"]), cached_json)
    return cached_json


def _normalize_whisper_json(raw_path: Path) -> dict:
    """
    whisper.cpp's -oj output schema (as of recent builds) looks like:
    {
      "transcription": [
        {"timestamps": {"from": "00:00:00,000", "to": "00:00:00,320"},
         "offsets": {"from": 0, "to": 320}, "text": " Hello"},
        ...
      ]
    }
    We flatten this to: {"words": [{"word": str, "start": float_sec, "end": float_sec,
    "has_leading_space": bool}, ...]}

    IMPORTANT (fixed after real output showed broken spacing in captions):
    Whisper's tokenizer encodes word-boundary information via a LEADING SPACE
    on the raw token text itself -- e.g. "This is a pause." tokenizes to
    ['This', ' is', ' a', ' pause', '.'], where the space at the start of
    ' is' means "this begins a new word" and the ABSENCE of a leading space
    on '.' means "attach directly to the previous token, no space before it."
    This also applies to sub-word fragments: a word split across multiple
    tokens (e.g. "hairdresser" -> "ha", "ird", "ress", "er") has NO leading
    space on the continuation fragments, meaning they should be glued
    together with zero spaces, not one each.

    We previously called .strip() on this text, which destroys the leading
    space and therefore destroys this exact signal -- that's why downstream
    joining logic had no way to know whether to put a space before a token,
    and defaulted to always adding one, producing ". They" instead of ". They"
    -- sorry, producing space-before-punctuation and un-glued sub-word
    fragments like "ha ird ress er" instead of "hairdresser".

    We now record has_leading_space BEFORE stripping, and keep it alongside
    the stripped word text so downstream stages (stage_windows.py,
    stage_captions.py) can reconstruct correct spacing when joining tokens
    back into readable text.
    """
    raw = load_json(raw_path)
    words = []
    for entry in raw.get("transcription", []):
        raw_text = entry.get("text", "")
        has_leading_space = raw_text.startswith(" ")
        text = raw_text.strip()
        if not text:
            continue
        offsets = entry.get("offsets", {})
        start_ms = offsets.get("from", 0)
        end_ms = offsets.get("to", 0)
        words.append({
            "word": text,
            "start": start_ms / 1000.0,
            "end": end_ms / 1000.0,
            "has_leading_space": has_leading_space,
        })
    return {"words": words}


def load_transcript(transcript_json_path: Path) -> list[dict]:
    """Convenience loader returning the flat word list."""
    data = load_json(transcript_json_path)
    return data["words"]