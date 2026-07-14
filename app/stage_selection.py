"""
Stage 5-6: Send candidate windows (text + start/end only, NOT word-level
timestamps) to Groq running Llama 3.3 70B, and get back a structured list
of the best clip-worthy moments.

IMPORTANT (fixed after real output showed clips starting/ending mid-thought):
Groq now selects a CONTIGUOUS RANGE of windows per clip (start_window_id
to end_window_id), not a single window_id. This exists because
stage_windows.py chunks the transcript at sentence/pause boundaries, which
means individual windows are sentence-sized -- but a coherent "story" or
"point" in the source material is usually made of SEVERAL consecutive
sentences. Forcing Groq to pick exactly one atomic window per clip meant
it could never express "the real story spans windows 4 through 7"; it
could only pick window 4 alone (incomplete) or window 7 alone (missing
setup), either of which plays back as a fragment that starts or ends
mid-thought. Selecting a range fixes this at the source, rather than
trying to patch it after the fact.

Token cost note: only window["text"], window["start"], window["end"] are
serialized into the prompt. The full word-level transcript from
stage_transcribe.py never touches this API call.

We use Groq's JSON mode (response_format={"type": "json_object"}) rather
than just instructing "reply in JSON" in the prompt, since relying on
prompt-following alone produces malformed JSON often enough to matter at
batch scale.
"""
import json
from pathlib import Path

import requests

from . import config
from .util import get_logger, save_json

logger = get_logger("stage_selection")

SYSTEM_PROMPT_TEMPLATE = """You are an expert short-form video editor who finds the most engaging, \
self-contained STORIES or POINTS in long-form video transcripts to turn into vertical clips \
(like YouTube Shorts / Instagram Reels / TikTok).

You will be given a numbered list of transcript windows, in chronological order, each with \
a window_id, start time, end time, and the spoken text for that window. Each window is a \
short, sentence-level chunk -- usually too short by itself to be a complete story or point.

Your job is to identify CONTIGUOUS RANGES of windows (one or more consecutive window_ids, \
in order, with no gaps) that together form one complete, standalone clip. Most good clips \
will span MULTIPLE consecutive windows -- a setup, a development, and a payoff rarely fit \
in a single sentence-sized window. Only use a single-window range if that one window is \
genuinely already a complete thought on its own.

A good clip (regardless of how many windows it spans):
- Makes sense without additional context (a complete thought, story, or point -- has a \
  beginning, middle, and end within the clip itself)
- Has a strong hook in the first few seconds
- Is emotionally engaging, surprising, funny, or highly informative
- Does not rely on visuals or context that were established earlier and are now missing
- Does NOT cut off before the point/story is resolved, and does NOT start after its setup \
  has already happened off-screen

For each clip you select, respond with its start_window_id (the first window_id in the \
range), end_window_id (the last window_id in the range, inclusive -- equal to \
start_window_id if it's a single window), a hook_score from 0-100 (how likely this clip is \
to grab attention in the first 3 seconds), and a short reason explaining why this exact \
range forms a complete, standalone clip.

Ranges must be contiguous (e.g. windows 4,5,6,7 -- never 4,6,7 skipping 5) and must not \
overlap with each other. Only select ranges that genuinely stand alone. It's fine to select \
zero, few, or many clips depending on the material -- do not pad your selection to hit some \
quota, and do not make ranges longer than necessary to complete the thought.

Keep total clip duration (end time of the last window minus start time of the first window \
in the range) roughly between {min_sec:.0f} and {max_sec:.0f} seconds. If a genuinely \
complete story needs to run a bit longer than {max_sec:.0f}s, that's acceptable -- do not \
cut a real payoff short just to hit the target -- but do not include extra unrelated windows \
past the story's natural end just to pad length.

Respond ONLY with a JSON object of this exact shape, nothing else:
{{
  "selections": [
    {{"start_window_id": 4, "end_window_id": 7, "hook_score": 85, "reason": "Sets up a surprising claim in window 4, develops it through 5-6, and resolves it in window 7"}}
  ]
}}
"""

# Target clip length range shown to Groq. See config.py for the rationale
# on why this differs from WINDOW_MIN_SEC/WINDOW_MAX_SEC.
CLIP_TARGET_MIN_SEC = config.CLIP_TARGET_MIN_SEC
CLIP_TARGET_MAX_SEC = config.CLIP_TARGET_MAX_SEC


def select_best_moments(windows: list[dict], work_dir: Path) -> Path:
    """
    windows: output of stage_windows.build_windows()
    Returns path to selections.json containing the LLM's picks, with each
    selection's start/end/text MERGED across its full window range (not
    just the boundary windows) for convenience downstream.
    """
    if not config.GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY environment variable is not set. "
            "Export it or pass it into the container at runtime."
        )

    if not windows:
        logger.warning("No windows to send to Groq -- transcript may be empty")
        return _save_selections([], work_dir)

    numbered_windows = [
        {"window_id": w["window_id"], "start": w["start"], "end": w["end"], "text": w["text"]}
        for w in windows
    ]

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        min_sec=CLIP_TARGET_MIN_SEC, max_sec=CLIP_TARGET_MAX_SEC
    )

    user_prompt = (
        "Transcript windows:\n\n" +
        json.dumps(numbered_windows, indent=None)
    )

    response = requests.post(
        config.GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {config.GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": config.GROQ_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.3,
            "reasoning_effort": "low",
            "include_reasoning": False,
        },
        timeout=120,
    )

    if response.status_code != 200:
        logger.error("Groq API error %d: %s", response.status_code, response.text[:1000])
        raise RuntimeError(f"Groq API request failed: {response.status_code}")

    result = response.json()
    message = result["choices"][0]["message"]
    raw_content = message.get("content") or ""

    if not raw_content.strip():
        logger.error("Groq returned empty content. Full message: %s", json.dumps(message)[:1000])
        raise RuntimeError("Groq response had empty content field")

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as e:
        logger.error("Groq returned malformed JSON despite json_object mode: %s", raw_content[:500])
        raise RuntimeError(f"Failed to parse Groq response as JSON: {e}")

    raw_selections = parsed.get("selections", [])
    logger.info("Groq selected %d candidate clip ranges out of %d windows", len(raw_selections), len(windows))

    windows_by_id = {w["window_id"]: w for w in windows}
    merged = []
    for sel in raw_selections:
        merged_selection = _merge_window_range(sel, windows_by_id)
        if merged_selection is not None:
            merged.append(merged_selection)

    merged = _dedup_overlapping(merged)
    return _save_selections(merged, work_dir)


def _merge_window_range(sel: dict, windows_by_id: dict):
    """
    Takes one {"start_window_id", "end_window_id", "hook_score", "reason"}
    selection from Groq and merges the underlying windows in that
    (inclusive) range into a single clip dict with combined start/end/text.

    Validates that the range is well-formed (both ids exist, start <= end,
    and every window_id in between actually exists -- i.e. no gaps) before
    merging. Malformed ranges are logged and skipped rather than silently
    producing a wrong clip.
    """
    start_id = sel.get("start_window_id")
    end_id = sel.get("end_window_id")

    if start_id is None or end_id is None:
        logger.warning("Selection missing start_window_id/end_window_id, skipping: %s", sel)
        return None

    if start_id > end_id:
        logger.warning(
            "Selection has start_window_id (%s) > end_window_id (%s), skipping", start_id, end_id
        )
        return None

    range_ids = list(range(start_id, end_id + 1))
    missing = [wid for wid in range_ids if wid not in windows_by_id]
    if missing:
        logger.warning(
            "Selection range [%s-%s] references missing window_id(s) %s, skipping",
            start_id, end_id, missing,
        )
        return None

    range_windows = [windows_by_id[wid] for wid in range_ids]
    combined_text = " ".join(w["text"] for w in range_windows).strip()

    return {
        "start_window_id": start_id,
        "end_window_id": end_id,
        "start": range_windows[0]["start"],
        "end": range_windows[-1]["end"],
        "text": combined_text,
        "hook_score": sel.get("hook_score", 0),
        "reason": sel.get("reason", ""),
    }


def _dedup_overlapping(selections: list[dict], overlap_threshold: float = 0.5) -> list[dict]:
    """
    If two selected clip ranges overlap significantly in time, keep only
    the higher hook_score one. With range-based selection, Groq is
    instructed not to produce overlapping ranges, but this remains a
    safety net in case it does anyway (e.g. two ranges both including
    window 5).
    """
    if not selections:
        return selections

    sorted_sel = sorted(selections, key=lambda s: s["start"])
    result = [sorted_sel[0]]

    for current in sorted_sel[1:]:
        last = result[-1]
        overlap = min(last["end"], current["end"]) - max(last["start"], current["start"])
        current_duration = current["end"] - current["start"]

        if overlap > 0 and (overlap / current_duration) > overlap_threshold:
            if current["hook_score"] > last["hook_score"]:
                result[-1] = current
            # else: keep last, drop current
        else:
            result.append(current)

    return result


def _save_selections(selections: list[dict], work_dir: Path) -> Path:
    out_path = work_dir / "selections.json"
    save_json(out_path, selections)
    logger.info("Saved %d final selections to %s", len(selections), out_path)
    return out_path