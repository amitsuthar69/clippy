from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Make the project package importable when this file sits beside the repo root.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # type: ignore
from app.run_render import run as run_render  # type: ignore
from app.run_selection import run as run_selection  # type: ignore

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "webui" / "static"
JOBS_DIR = config.BASE_DIR / "webui_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

Stage = Literal[
    "idle",
    "queued",
    "downloading",
    "uploading",
    "selection_running",
    "selection_complete",
    "render_running",
    "complete",
    "error",
]


@dataclass
class Job:
    id: str
    created_at: float
    source_type: Literal["url", "upload"]
    source_value: str
    status: Stage = "idle"
    message: str = "Queued"
    updated_at: float = 0.0
    stage_started_at: float | None = None
    input_path: str | None = None
    video_name: str | None = None
    work_dir: str | None = None
    selections: list[dict[str, Any]] = field(default_factory=list)
    clips: list[dict[str, Any]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    error: str | None = None
    render_ready: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


jobs: dict[str, Job] = {}
job_lock = threading.Lock()


def _add_log(job: Job, message: str) -> None:
    job.logs.append(message)
    if len(job.logs) > 120:
        job.logs[:] = job.logs[-120:]


def _set_job_state(job: Job, status: Stage, message: str, *, render_ready: bool | None = None) -> None:
    job.status = status
    job.message = message
    job.updated_at = time.time()
    if status in {"downloading", "uploading", "selection_running", "render_running"}:
        job.stage_started_at = job.updated_at
    if render_ready is not None:
        job.render_ready = render_ready


class JobLogHandler(logging.Handler):
    def __init__(self, job: Job):
        super().__init__()
        self.job = job
        self._thread_id: int | None = None

    def bind_thread(self) -> None:
        self._thread_id = threading.get_ident()

    def filter(self, record: logging.LogRecord) -> bool:
        return self._thread_id is None or record.thread == self._thread_id

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            _add_log(self.job, msg)
        except Exception:
            pass


def _safe_filename(name: str, default: str = "video.mp4") -> str:
    name = Path(name).name.strip()
    if not name:
        return default
    return "".join(ch for ch in name if ch.isalnum() or ch in (".", "-", "_", " "))[:180] or default


def _download_youtube(job: Job, url: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(dest_dir / "source.%(ext)s")
    cmd = [
        "yt-dlp",
        "-f",
        "bv*+ba/b",
        "--merge-output-format",
        "mp4",
        "--restrict-filenames",
        "-o",
        outtmpl,
        url,
    ]
    _add_log(job, f"Running yt-dlp for {url}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        for line in proc.stdout.splitlines():
            _add_log(job, line)
    if proc.stderr:
        for line in proc.stderr.splitlines():
            _add_log(job, line)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp failed with exit code {proc.returncode}")

    candidates = sorted(dest_dir.glob("source.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise RuntimeError("yt-dlp finished but no output file was found")
    return candidates[0]


def _copy_upload(job: Job, upload: UploadFile, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    filename = _safe_filename(upload.filename or "video.mp4")
    target = dest_dir / filename
    with target.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return target


def _refresh_results(job: Job) -> None:
    if not job.work_dir or not job.video_name:
        return

    work_dir = Path(job.work_dir)
    selections_path = work_dir / "selections.json"
    if selections_path.exists():
        try:
            job.selections = json.loads(selections_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    output_dir = config.OUTPUT_DIR / Path(job.video_name).stem
    if output_dir.exists():
        clips = []
        for p in sorted(output_dir.glob("clip_*.mp4")):
            clips.append(
                {
                    "name": p.name,
                    "path": str(p),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                }
            )
        job.clips = clips


def _run_pipeline(job: Job) -> None:
    handler = JobLogHandler(job)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    handler.bind_thread()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        source_path = Path(job.input_path or "")
        if not source_path.exists():
            raise FileNotFoundError(f"Input video not found: {source_path}")

        job.video_name = source_path.name
        job.work_dir = str(config.WORK_DIR / source_path.stem)

        _set_job_state(job, "selection_running", "Running selection stage")
        _add_log(job, "Starting selection stage")
        run_selection(source_path)

        _set_job_state(job, "selection_complete", "Selection complete; review picks and start render", render_ready=True)
        _refresh_results(job)
        _add_log(job, "Selection complete")
    except Exception as exc:
        _set_job_state(job, "error", "Job failed")
        job.error = str(exc)
        _add_log(job, f"ERROR: {exc}")
    finally:
        root.removeHandler(handler)
        _refresh_results(job)


def _run_render_stage(job: Job) -> None:
    handler = JobLogHandler(job)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    handler.bind_thread()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        source_path = Path(job.input_path or "")
        if not source_path.exists():
            raise FileNotFoundError(f"Input video not found: {source_path}")
        if not job.render_ready:
            raise RuntimeError("Selection stage has not completed yet")

        _set_job_state(job, "render_running", "Rendering clips")
        _add_log(job, "Starting render stage")
        run_render(source_path)

        _set_job_state(job, "complete", "All clips rendered")
        _add_log(job, "Render complete")
    except Exception as exc:
        _set_job_state(job, "error", "Job failed during render")
        job.error = str(exc)
        _add_log(job, f"ERROR: {exc}")
    finally:
        root.removeHandler(handler)
        _refresh_results(job)


app = FastAPI(title="Clippy Web UI", version="0.2.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.post("/api/jobs")
async def create_job(
    source_type: str = Form(...),
    source_url: str = Form(""),
    upload: UploadFile | None = File(None),
):
    if source_type not in {"url", "upload"}:
        raise HTTPException(status_code=400, detail="source_type must be 'url' or 'upload'")

    job_id = uuid.uuid4().hex[:12]
    job = Job(
        id=job_id,
        created_at=time.time(),
        updated_at=time.time(),
        source_type=source_type,
        source_value="",
    )
    with job_lock:
        jobs[job_id] = job

    base_dir = JOBS_DIR / job_id
    input_dir = base_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    if source_type == "url":
        if not source_url.strip():
            raise HTTPException(status_code=400, detail="source_url is required")
        job.source_value = source_url.strip()
    else:
        if upload is None:
            raise HTTPException(status_code=400, detail="upload is required")
        job.source_value = upload.filename or "upload"
        _set_job_state(job, "uploading", "Saving uploaded video")
        job.input_path = str(_copy_upload(job, upload, input_dir))
        await upload.close()

    def worker() -> None:
        try:
            if source_type == "url":
                _set_job_state(job, "downloading", "Downloading from YouTube")
                job.input_path = str(_download_youtube(job, source_url.strip(), input_dir))
            else:
                assert job.input_path is not None

            _add_log(job, f"Input ready: {job.input_path}")
            _run_pipeline(job)
        except Exception as exc:
            _set_job_state(job, "error", "Job failed")
            job.error = str(exc)
            _add_log(job, f"ERROR: {exc}")

    threading.Thread(target=worker, daemon=True).start()
    return JSONResponse({"job_id": job_id})


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    _refresh_results(job)
    return job.to_dict()


@app.post("/api/jobs/{job_id}/render")
def start_render(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status == "render_running":
        raise HTTPException(status_code=409, detail="Render is already running")
    if job.status == "complete":
        raise HTTPException(status_code=409, detail="Render has already completed")
    if job.status != "selection_complete":
        raise HTTPException(status_code=400, detail="Render is available only after selection completes")
    if not job.render_ready:
        raise HTTPException(status_code=400, detail="Selection stage has not completed yet")

    def worker() -> None:
        _run_render_stage(job)

    threading.Thread(target=worker, daemon=True).start()
    return JSONResponse({"ok": True})


@app.get("/api/jobs/{job_id}/download/{filename}")
def download_clip(job_id: str, filename: str):
    job = jobs.get(job_id)
    if not job or not job.video_name:
        raise HTTPException(status_code=404, detail="Job not found")
    target = config.OUTPUT_DIR / Path(job.video_name).stem / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path=target, filename=target.name, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/selection-file")
def selection_file(job_id: str):
    job = jobs.get(job_id)
    if not job or not job.work_dir:
        raise HTTPException(status_code=404, detail="Job not found")
    path = Path(job.work_dir) / "selections.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Selection file not found")
    return FileResponse(path=path, filename="selections.json", media_type="application/json")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("webui_server:app", host="127.0.0.1", port=8000, reload=False, access_log=False)
