import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def run_cmd(cmd: list[str], logger: logging.Logger, check: bool = True) -> subprocess.CompletedProcess:
    """
    Run a subprocess command, streaming stderr/stdout to our logger instead of
    swallowing it. ffmpeg/whisper.cpp write progress to stderr, so we capture
    both and only raise on non-zero exit if check=True.
    """
    logger.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        logger.debug("stdout: %s", result.stdout[-2000:])
    if result.stderr:
        logger.debug("stderr: %s", result.stderr[-2000:])
    if check and result.returncode != 0:
        logger.error("Command failed (%d): %s", result.returncode, " ".join(cmd))
        logger.error("stderr tail: %s", result.stderr[-4000:])
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{result.stderr[-2000:]}")
    return result


def file_hash(path: Path, chunk_size: int = 1 << 20) -> str:
    """Hash file contents (not just path/mtime) so cache keys are content-addressed."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()[:16]


def stage_cache_key(input_hash: str, stage_name: str, config_fingerprint: dict) -> str:
    """
    Combine input file hash + stage name + relevant config values into one key.
    Any config change (e.g. different WINDOW_MAX_SEC) invalidates the cache
    automatically instead of silently reusing stale output.
    """
    fingerprint_str = json.dumps(config_fingerprint, sort_keys=True)
    combined = f"{input_hash}:{stage_name}:{fingerprint_str}"
    return hashlib.sha256(combined.encode()).hexdigest()[:16]


def load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
