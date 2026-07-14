"""
Stage 4: Group the flat word-level transcript into candidate "windows" --
chunks of speech bounded by natural pauses, sized within
[WINDOW_MIN_SEC, WINDOW_MAX_SEC].

Boundary logic, in priority order:
1. Filter out non-speech markers (e.g. "[MUSIC PLAYING]") before windowing.
   whisper.cpp tries to force word-level timestamps onto these bracketed
   tokens and produces garbage durations (single syllables spanning many
   seconds), which corrupts both window boundaries and, later, captions.
2. Close a window on a silence gap >= SILENCE_GAP_SEC, but only once
   WINDOW_MIN_SEC has been reached (avoids tiny fragments).
3. If no silence gap occurs and we've reached WINDOW_MAX_SEC, force a split
   at the nearest preceding sentence-ending punctuation (. ! ?) instead of
   an arbitrary word boundary. This matters for continuous narration/VO
   (trailers, monologues, lecture-style speech) where pauses are rare or
   absent for tens of seconds at a stretch -- without this fallback you get
   one giant window covering almost the whole clip, which gives the
   downstream LLM nothing granular to select from.
4. If neither a pause nor punctuation is available before WINDOW_MAX_SEC
   (rare - e.g. run-on speech with no punctuation at all), force a hard cut
   at the word boundary closest to WINDOW_MAX_SEC.

Output of this stage is what gets sent to Groq -- plain text + start/end
per window, NOT the full word-level timestamp data. That distinction
matters for token cost: see stage_selection.py for what's actually
transmitted in the API request.
"""
import re
from pathlib import Path

from . import config
from .util import get_logger, save_json

logger = get_logger("stage_windows")

# Tokens whisper.cpp emits for non-speech audio events. These arrive as
# individual word-like fragments (e.g. "[", "M", "US", "IC", "PLAY", "ING", "]"
# for "[MUSIC PLAYING]") each with wildly inflated durations, since there's no
# real speech to align timestamps to. We strip any word that is purely
# bracket/punctuation-only AND any run of words that were originally inside
# a bracketed span, by detecting "[" ... "]" pairs in the raw word stream.
_SENTENCE_END_RE = re.compile(r"[.!?]$")


def _strip_non_speech_markers(words: list[dict]) -> list[dict]:
    """
    Remove words that fall inside a [...] span (whisper.cpp's convention for
    non-speech audio events like [MUSIC PLAYING], [APPLAUSE], [LAUGHTER]).
    Also drops any leftover standalone bracket tokens.
    """
    cleaned = []
    inside_bracket = False

    for w in words:
        token = w["word"].strip()

        if token.startswith("["):
            inside_bracket = True
            # if the same token also closes the bracket (e.g. "[MUSIC]"), don't carry state over
            if token.endswith("]"):
                inside_bracket = False
            continue

        if inside_bracket:
            if token.endswith("]"):
                inside_bracket = False
            continue

        if token in ("[", "]"):
            continue

        cleaned.append(w)

    removed = len(words) - len(cleaned)
    if removed:
        logger.info("Stripped %d non-speech marker tokens from transcript", removed)
    return cleaned


def build_windows(words: list[dict]) -> list[dict]:
    """
    words: [{"word": str, "start": float, "end": float}, ...]
    Returns: [{"window_id": int, "start": float, "end": float, "text": str}, ...]
    """
    words = _strip_non_speech_markers(words)
    if not words:
        return []

    windows = []
    current_words = [words[0]]
    window_id = 0
    # Index (within current_words) of the last word ending a sentence,
    # tracked so we can fall back to a punctuation split if no pause occurs.
    last_sentence_end_idx = 0 if _SENTENCE_END_RE.search(words[0]["word"].strip()) else None

    i = 1
    while i < len(words):
        prev_word = words[i - 1]
        word = words[i]
        gap = word["start"] - prev_word["end"]
        window_duration = word["end"] - current_words[0]["start"]

        is_pause_boundary = gap >= config.SILENCE_GAP_SEC
        is_over_max = window_duration >= config.WINDOW_MAX_SEC
        is_over_min = (prev_word["end"] - current_words[0]["start"]) >= config.WINDOW_MIN_SEC

        should_close_on_pause = is_pause_boundary and is_over_min

        if should_close_on_pause:
            windows.append(_finalize_window(window_id, current_words))
            window_id += 1
            current_words = [word]
            last_sentence_end_idx = 0 if _SENTENCE_END_RE.search(word["word"].strip()) else None
            i += 1
            continue

        if is_over_max:
            # No pause arrived in time. Prefer splitting at the last sentence
            # boundary we saw inside the current window, so we don't cut
            # mid-sentence. Only fall back to a hard cut at the current word
            # if we never saw any sentence-ending punctuation at all.
            if last_sentence_end_idx is not None and last_sentence_end_idx > 0:
                split_at = last_sentence_end_idx + 1  # keep the sentence-ending word in this window
                windows.append(_finalize_window(window_id, current_words[:split_at]))
                window_id += 1
                leftover = current_words[split_at:] + [word]
                current_words = leftover
                last_sentence_end_idx = None
                for idx, w in enumerate(current_words):
                    if _SENTENCE_END_RE.search(w["word"].strip()):
                        last_sentence_end_idx = idx
                i += 1
                continue
            else:
                # Hard cut: no punctuation seen, no pause seen, window is too long.
                logger.warning(
                    "Forcing hard cut at %.1fs with no punctuation or pause available "
                    "(run-on speech with no sentence breaks)", window_duration
                )
                windows.append(_finalize_window(window_id, current_words))
                window_id += 1
                current_words = [word]
                last_sentence_end_idx = 0 if _SENTENCE_END_RE.search(word["word"].strip()) else None
                i += 1
                continue

        # Normal case: keep accumulating
        current_words.append(word)
        if _SENTENCE_END_RE.search(word["word"].strip()):
            last_sentence_end_idx = len(current_words) - 1
        i += 1

    if current_words:
        windows.append(_finalize_window(window_id, current_words))

    logger.info("Built %d candidate windows from %d words", len(windows), len(words))
    return windows


def _finalize_window(window_id: int, words: list[dict]) -> dict:
    text = _join_words_with_spacing(words)
    return {
        "window_id": window_id,
        "start": round(words[0]["start"], 2),
        "end": round(words[-1]["end"], 2),
        "text": text,
    }


def _join_words_with_spacing(words: list[dict]) -> str:
    """
    Reassembles word tokens into readable text using each token's
    has_leading_space flag (set in stage_transcribe.py from whisper.cpp's
    own tokenizer output) rather than always inserting a space between
    tokens. Fixes two visible bugs from always-space joining: a space
    appearing before punctuation (". They" instead of ". They" -- i.e.
    "text ." instead of "text."), and sub-word fragments staying separated
    ("ha ird ress er" instead of "hairdresser"). Falls back to "always
    space" behavior for any token missing the flag (e.g. defensive default
    for older cached transcripts from before this fix).
    """
    parts = []
    for idx, w in enumerate(words):
        has_leading_space = w.get("has_leading_space", True)
        if idx > 0 and has_leading_space:
            parts.append(" ")
        parts.append(w["word"])
    return "".join(parts).strip()


def save_windows(windows: list[dict], work_dir: Path) -> Path:
    out_path = work_dir / "windows.json"
    save_json(out_path, windows)
    logger.info("Saved %d windows to %s", len(windows), out_path)
    return out_path