"""
Central config for the pipeline. Everything overridable via env vars so the
same image works locally and on HF Spaces without rebuilding.
"""
import os
from pathlib import Path

# ---- Paths (all inside the container) ----
BASE_DIR = Path(os.environ.get("OS_BASE_DIR", "/data"))
INPUT_DIR = BASE_DIR / "input"
WORK_DIR = BASE_DIR / "work"          # scratch space for intermediate files per job
OUTPUT_DIR = BASE_DIR / "output"      # final clips land here
CACHE_DIR = BASE_DIR / "cache"        # hashed intermediate artifacts (idempotency)

WHISPER_MODELS_DIR = Path(os.environ.get("WHISPER_MODELS_DIR", "/app/models"))
FACE_MODELS_DIR = Path(os.environ.get("FACE_MODELS_DIR", "/app/face_models"))

for d in (INPUT_DIR, WORK_DIR, OUTPUT_DIR, CACHE_DIR, WHISPER_MODELS_DIR, FACE_MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- whisper.cpp ----
WHISPER_BIN = os.environ.get("WHISPER_BIN", "/app/whisper.cpp/build/bin/whisper-cli")
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL_NAME", "small.en")
WHISPER_MODEL_PATH = WHISPER_MODELS_DIR / f"ggml-{WHISPER_MODEL_NAME}.bin"
WHISPER_THREADS = int(os.environ.get("WHISPER_THREADS", "5"))  # matches HF free tier 2 vCPU

# Language whisper.cpp should transcribe in, e.g. "en", "hi", "es". Defaults
# to "en" to match the default small.en model. IMPORTANT: this only works
# for languages other than English if WHISPER_MODEL_NAME is a MULTILINGUAL
# model (i.e. does NOT end in ".en" -- see stage_transcribe.py for why).
# For Hindi: set WHISPER_MODEL_NAME=small (or medium/large-v3) AND
# WHISPER_LANGUAGE=hi together -- one without the other will not work.
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "en")

# ---- Audio ----
AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1

# ---- Windowing (for Groq candidate selection) ----
WINDOW_MIN_SEC = float(os.environ.get("WINDOW_MIN_SEC", "20"))
WINDOW_MAX_SEC = float(os.environ.get("WINDOW_MAX_SEC", "30"))
SILENCE_GAP_SEC = float(os.environ.get("SILENCE_GAP_SEC", "0.5"))  # pause = sentence/topic boundary

# ---- Clip target length (for Groq's multi-window range selection) ----
# Wider than WINDOW_MIN_SEC/WINDOW_MAX_SEC above, which bound individual
# sentence-level windows -- a selected CLIP is typically several windows
# stitched together (see stage_selection.py), so its natural length runs
# longer than any single window's cap.
CLIP_TARGET_MIN_SEC = float(os.environ.get("CLIP_TARGET_MIN_SEC", "20"))
CLIP_TARGET_MAX_SEC = float(os.environ.get("CLIP_TARGET_MAX_SEC", "60"))

# ---- Groq ----
# NOTE: llama-3.3-70b-versatile was announced deprecated by Groq on 2026-06-17.
# openai/gpt-oss-120b is Groq's recommended replacement and, as of the free-tier
# limits checked during setup, has a HIGHER daily token cap (200K TPD) than the
# old model had (100K TPD), so it's the better default even independent of the
# deprecation. Override via env var if you want a different model.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# ---- Output clips ----
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
OUTPUT_FPS = 30

# ---- Face detection (smart crop) ----
FACE_DETECT_EVERY_N_FRAMES = int(os.environ.get("FACE_DETECT_EVERY_N_FRAMES", "5"))
FACE_CROP_SMOOTHING = 0.15  # exponential smoothing factor for crop-center jitter reduction

# ---- Captions ----
CAPTION_FONT = os.environ.get("CAPTION_FONT", "Arial")
CAPTION_FONT_SIZE = int(os.environ.get("CAPTION_FONT_SIZE", "72"))
CAPTION_HIGHLIGHT_COLOR = "&H0000D7FF"  # ASS BGR format: gold/yellow highlight
CAPTION_BASE_COLOR = "&H00FFFFFF"       # white
CAPTION_MAX_WORDS_PER_LINE = 4