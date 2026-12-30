import os
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

import torch
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from pipeline import HumanizerPipeline, PipelineConfig
from pipeline.detector import resolve_device

load_dotenv()

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_RETAINED_JOBS = 20

LOW_RAM_MODE = os.getenv("LOW_RAM_MODE", "false").lower() == "true"
if LOW_RAM_MODE:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
CACHE_PATH = os.getenv("CACHE_PATH", "pipeline_cache.sqlite")
OFFLINE_HF = os.getenv("HF_HUB_OFFLINE", "0") == "1"
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
]

app = FastAPI(title="Doc Humanizer API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS != ["*"] else ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

EXECUTOR = ThreadPoolExecutor(max_workers=1)
JOBS: Dict[str, dict] = {}
JOB_ORDER: List[str] = []


def _cleanup_old_jobs() -> None:
    while len(JOB_ORDER) > MAX_RETAINED_JOBS:
        old_id = JOB_ORDER.pop(0)
        old = JOBS.pop(old_id, None)
        if old and old.get("work_dir") and os.path.isdir(old["work_dir"]):
            shutil.rmtree(old["work_dir"], ignore_errors=True)


def _run_job(job_id: str) -> None:
    job = JOBS[job_id]
    job["status"] = "running"

    def log_cb(msg: str) -> None:
        job["logs"].append(msg)

    cfg = PipelineConfig(
        target_score=job["target_score"],
        para_threshold=job["para_threshold"],
        low_ram_mode=LOW_RAM_MODE,
        fakespot_only=job["fakespot_only"],
        cache_path=CACHE_PATH,
        offline_hf=OFFLINE_HF,
    )
    pipe = HumanizerPipeline(cfg, api_key=job.get("api_key") or None)
    try:
        res = pipe.humanize(
            docx_path=job["input_path"],
            out_path=job["output_path"],
            check_only=(job["mode"] == "check"),
            progress_cb=log_cb,
        )
        job["result"] = res
        job["status"] = "completed"
    except Exception as exc:
        job["error"] = str(exc)
        job["status"] = "failed"
    finally:
        job.pop("api_key", None)
        pipe.close()


@app.get("/health")
def health() -> dict:
    dev = resolve_device("auto")
    return {
        "status": "ok",
        "device": dev,
        "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "low_ram_mode": LOW_RAM_MODE,
        "has_server_api_key": bool(
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        ),
    }


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    mode: str = Form("humanize"),
    target_score: float = Form(18.0),
    para_threshold: float = Form(20.0),
    fakespot_only: bool = Form(False),
    api_key: Optional[str] = Form(None),
) -> dict:
    if mode not in ("check", "humanize"):
        raise HTTPException(status_code=400, detail="mode must be 'check' or 'humanize'")
    if not file.filename or not file.filename.lower().endswith(".docx"):
        raise HTTPException(status_code=400, detail="Only .docx files are supported")

    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 25 MB limit")

    if mode == "humanize" and not (
        (api_key and api_key.strip())
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    ):
        raise HTTPException(
            status_code=400,
            detail="No Gemini API key configured on server or provided in request.",
        )

    job_id = uuid.uuid4().hex[:12]
    work_dir = tempfile.mkdtemp(prefix=f"humanizer_{job_id}_")
    in_path = os.path.join(work_dir, "input.docx")
    out_path = os.path.join(work_dir, "output.docx")
    with open(in_path, "wb") as f:
        f.write(data)

    stem = os.path.splitext(os.path.basename(file.filename))[0]
    JOBS[job_id] = {
        "job_id": job_id,
        "filename": file.filename,
        "download_name": f"{stem}_humanized.docx",
        "mode": mode,
        "target_score": float(target_score),
        "para_threshold": float(para_threshold),
        "fakespot_only": bool(fakespot_only),
        "api_key": api_key.strip() if api_key else None,
        "work_dir": work_dir,
        "input_path": in_path,
        "output_path": out_path,
        "status": "queued",
        "logs": [],
        "result": None,
        "error": None,
    }
    JOB_ORDER.append(job_id)
    _cleanup_old_jobs()

    EXECUTOR.submit(_run_job, job_id)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job["job_id"],
        "filename": job["filename"],
        "mode": job["mode"],
        "status": job["status"],
        "logs": job["logs"],
        "result": job["result"],
        "error": job["error"],
        "download_ready": (
            job["status"] == "completed"
            and job["mode"] == "humanize"
            and os.path.isfile(job["output_path"])
        ),
    }


@app.get("/api/jobs/{job_id}/download")
def download_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "completed" or not os.path.isfile(job["output_path"]):
        raise HTTPException(status_code=400, detail="Output file is not ready")
    return FileResponse(
        path=job["output_path"],
        filename=job["download_name"],
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
