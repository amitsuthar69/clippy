"""
Stage 8: Generate a karaoke-style .ass subtitle file for a single clip,
using the word-level timestamps preserved from stage_transcribe.py, then
burn it into the rendered clip (output of stage_render.py) via ffmpeg +
libass.

ASS karaoke mechanics (verified, not assumed):
- The kf<centiseconds> override tag (backslash-k-f in the actual ASS
  syntax) creates a left-to-right sweep fill per word -- this is what
  actually looks like "karaoke" (plain k does an instant color switch
  instead of a sweep).
- Each kf duration is in CENTISECONDS (1/100 sec) and is RELATIVE/
  SEQUENTIAL: word timings are NOT absolute -- each word's highlight
  starts when the previous word's kf duration elapses, counted from the
  Dialogue line's own Start time. Getting this wrong (e.g. using absolute
  timestamps per word) silently desyncs every word after the first.
- PrimaryColour = the highlighted color (revealed by the sweep),
  SecondaryColour = the base/not-yet-highlighted color. This is the
  opposite of what the names might suggest at first glance.
- Colors in ASS are AABBGGRR (alpha-BGR, NOT RGB), hex, and alpha 00 = opaque.

We group words into short caption lines (CAPTION_MAX_WORDS_PER_LINE from
config, default 4) rather than one giant Dialogue line per clip, since
that's both more readable on a 9:16 mobile frame and avoids the ASS line
overflowing screen width.
"""
from pathlib import Path

from . import config
from .util import get_logger, run_cmd

logger = get_logger("stage_captions")

ASS_HEADER_TEMPLATE = """[Script Info]
Title: Auto-generated karaoke captions
ScriptType: v4.00+
PlayResX: {play_res_x}
PlayResY: {play_res_y}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Karaoke,{font},{font_size},{highlight_color},{base_color},&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,0,2,40,40,80,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _format_ass_timestamp(seconds: float) -> str:
    """ASS timestamps are H:MM:SS.cc (centiseconds, NOT milliseconds)."""
    if seconds < 0:
        seconds = 0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centisecs = int(round((seconds - int(seconds)) * 100))
    if centisecs == 100:  # rounding edge case
        centisecs = 0
        secs += 1
    return f"{hours}:{minutes:02d}:{secs:02d}.{centisecs:02d}"


def _group_words_into_lines(clip_words: list[dict]) -> list[list[dict]]:
    """
    Groups word-tokens into caption lines of at most
    CAPTION_MAX_WORDS_PER_LINE REAL words each.

    IMPORTANT (fixed alongside the spacing fix above): a "token" from
    whisper.cpp is not always a real standalone word -- punctuation and
    sub-word fragments (has_leading_space=False) are meant to glue
    directly onto the previous token with no space. If we split lines by
    raw token count, a line boundary can land in the MIDDLE of a glued
    sequence (e.g. line ends after "ha", next line starts with "ird"),
    which would break the glue across two separate Dialogue lines and
    silently reintroduce the same bug we just fixed.

    So we count line length in REAL words (a new word = a token with
    has_leading_space=True, or the very first token in the clip), and
    only allow a line break at a real-word boundary -- any punctuation or
    sub-word continuation tokens are always kept in the same line as the
    word they attach to, even if that pushes the line slightly over the
    nominal word count.
    """
    lines = []
    current_line = []
    real_word_count_in_line = 0

    for idx, w in enumerate(clip_words):
        starts_new_real_word = w.get("has_leading_space", True) or idx == 0

        if starts_new_real_word and real_word_count_in_line >= config.CAPTION_MAX_WORDS_PER_LINE:
            lines.append(current_line)
            current_line = []
            real_word_count_in_line = 0

        current_line.append(w)
        if starts_new_real_word:
            real_word_count_in_line += 1

    if current_line:
        lines.append(current_line)

    return lines


def _build_karaoke_line_text(line_words: list[dict]) -> str:
    """
    Builds the {\\kf<cs>}word {\\kf<cs>}word ... text for one Dialogue line.

    Each word's \\kf duration matches its OWN spoken duration -- nothing
    else. Silence gaps between words are represented as their own
    zero-width \\kf segments (an empty-text karaoke token), NOT folded into
    the preceding word's duration.

    (Fixed after real playback showed the highlight visibly racing ahead
    of the speaker: folding the gap into the previous word's \\kf made the
    sweep advance through that word for gap-seconds longer than it was
    actually being spoken, so the highlight reached the NEXT word before
    it was said. \\kf timings are cumulative from the line's Start time,
    so inserting a separate timed-but-invisible segment for the gap keeps
    the running total correct without stretching any visible word's
    highlight duration past its actual speech.)

    Spacing between words (fixed after real captions showed ". They" with
    a stray space before punctuation, and "ha ird ress er" instead of
    "hairdresser"): whisper.cpp's tokenizer marks whether a token starts a
    new word via a LEADING SPACE on the raw token text -- preserved as
    has_leading_space on each word dict since stage_transcribe.py. We use
    that flag here instead of always inserting a space before every word,
    so punctuation attaches directly to the previous word and split
    sub-word fragments glue together with no space, matching how
    whisper.cpp's own tokenizer intended the text to be reassembled.
    """
    parts = []
    for idx, w in enumerate(line_words):
        duration_sec = w["end"] - w["start"]
        centisecs = max(1, int(round(duration_sec * 100)))  # \kf must be >= 1
        word_text = w["word"]

        has_leading_space = w.get("has_leading_space", True)
        prefix = " " if (idx > 0 and has_leading_space) else ""
        parts.append(f"{prefix}{{\\kf{centisecs}}}{word_text}")

        if idx + 1 < len(line_words):
            gap = line_words[idx + 1]["start"] - w["end"]
            if gap > 0:
                gap_centisecs = int(round(gap * 100))
                if gap_centisecs > 0:
                    # Empty-text \kf segment: advances the cumulative karaoke
                    # clock through the silence without highlighting any
                    # visible character and without introducing extra spacing.
                    parts.append(f"{{\\kf{gap_centisecs}}}")

    return "".join(parts)


def generate_ass_for_clip(
    all_words: list[dict],
    clip_start_sec: float,
    clip_end_sec: float,
    output_ass_path: Path,
) -> Path:
    """
    all_words: the FULL word-level transcript from stage_transcribe.py
        (absolute timestamps, relative to the original source video).
    clip_start_sec / clip_end_sec: this clip's window in the ORIGINAL
        video's timeline (same units as all_words' start/end).

    Selects only the words falling inside [clip_start_sec, clip_end_sec],
    re-bases their timestamps to be relative to the clip's own start
    (since the rendered clip file starts its own timeline at 0), and
    writes a complete .ass file.
    """
    clip_words = [
        w for w in all_words
        if w["start"] >= clip_start_sec and w["end"] <= clip_end_sec
    ]
    # Re-base timestamps: subtract clip_start_sec so word timings are
    # relative to the clip's own t=0, matching the rendered clip file.
    # has_leading_space is carried through unchanged -- it's a property of
    # the token's text/tokenization, not of timing, so rebasing time
    # doesn't affect it.
    rebased_words = [
        {
            "word": w["word"],
            "start": w["start"] - clip_start_sec,
            "end": w["end"] - clip_start_sec,
            "has_leading_space": w.get("has_leading_space", True),
        }
        for w in clip_words
    ]

    if not rebased_words:
        logger.warning(
            "No words found in clip range [%.1fs-%.1fs] -- captions will be empty",
            clip_start_sec, clip_end_sec,
        )

    header = ASS_HEADER_TEMPLATE.format(
        play_res_x=config.OUTPUT_WIDTH,
        play_res_y=config.OUTPUT_HEIGHT,
        font=config.CAPTION_FONT,
        font_size=config.CAPTION_FONT_SIZE,
        highlight_color=config.CAPTION_HIGHLIGHT_COLOR,
        base_color=config.CAPTION_BASE_COLOR,
    )

    lines = _group_words_into_lines(rebased_words)
    dialogue_lines = []
    for line_words in lines:
        if not line_words:
            continue
        start_ts = _format_ass_timestamp(line_words[0]["start"])
        end_ts = _format_ass_timestamp(line_words[-1]["end"])
        karaoke_text = _build_karaoke_line_text(line_words)
        dialogue_lines.append(
            f"Dialogue: 0,{start_ts},{end_ts},Karaoke,,0,0,0,,{karaoke_text}"
        )

    output_ass_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_ass_path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write("\n".join(dialogue_lines))
        f.write("\n")

    logger.info("Generated .ass captions with %d lines at %s", len(dialogue_lines), output_ass_path)
    return output_ass_path


def burn_captions(rendered_clip_path: Path, ass_path: Path, output_path: Path) -> Path:
    """
    Burns the .ass file into rendered_clip_path via ffmpeg's `ass` filter
    (libass), producing the final captioned output.

    NOTE: ffmpeg's ass filter needs the .ass file path escaped carefully
    if it contains special characters (colons on Windows paths, etc).
    Since our paths are always inside the Linux container under
    controlled directories, we don't do extra escaping here -- if you
    move this to run on paths outside our own working dirs, revisit this.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(rendered_clip_path),
        "-vf", f"ass={ass_path}",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-c:a", "copy",
        str(output_path),
    ]
    run_cmd(cmd, logger)

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg produced no output when burning captions: {output_path}")

    logger.info("Captions burned, final clip at %s", output_path)
    return output_path