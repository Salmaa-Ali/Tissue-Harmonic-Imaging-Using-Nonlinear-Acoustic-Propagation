from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .kwave_engine import run_comparison, run_experiments, run_focused_scan, run_grid_convergence, run_seed_repeats, run_simulation

app = FastAPI(title="K-Wave Tissue Harmonic Imaging API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    # Vite may choose another port when 5173 is occupied, and localhost and
    # 127.0.0.1 are distinct browser origins even when they resolve locally.
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)
# One wave solve at a time avoids GPU memory contention and improves stability.
pool = ThreadPoolExecutor(max_workers=1)
jobs: dict[str, dict] = {}


def _submit(kind, params, operation, supports_progress=False):
    job_id = str(uuid4())
    jobs[job_id] = {"id": job_id, "kind": kind, "status": "queued", "progress": 0,
                    "message": "Waiting for a simulation worker", "created_at": datetime.now(timezone.utc).isoformat(),
                    "result": None, "error": None}
    def progress_cb(pct, msg):
        jobs[job_id].update(progress=pct, message=msg)
    def work():
        jobs[job_id].update(status="running", progress=10, message="Building heterogeneous phantom and k-Wave grid")
        try:
            jobs[job_id].update(progress=20, message="Running full-wave propagation and acquiring array RF")
            result = operation(params, progress_cb=progress_cb) if supports_progress else operation(params)
            jobs[job_id].update(progress=95, message="Filtering, beamforming and evaluating image quality")
            jobs[job_id].update(status="complete", progress=100, message="Simulation ready", result=result)
        except Exception as exc:
            jobs[job_id].update(status="failed", progress=100, message="Simulation failed", error=str(exc))
    pool.submit(work)
    return {k: v for k, v in jobs[job_id].items() if k not in {"result", "error"}}


@app.get("/api/health")
def health():
    try:
        import kwave
        available, version = True, getattr(kwave, "__version__", "installed")
    except ImportError:
        available, version = False, None
    return {"status": "ok", "engine": "k-Wave-Python full-wave 2D solver",
            "kwave_available": available, "kwave_version": version}


@app.post("/api/simulations")
def create_simulation(params: dict):
    return _submit("simulation", params, run_simulation)


@app.post("/api/experiments")
def create_experiment(params: dict):
    return _submit("experiment", params, run_experiments, supports_progress=True)


@app.post("/api/comparisons")
def create_comparison(params: dict):
    return _submit("comparison", params, run_comparison, supports_progress=True)


@app.post("/api/focused-scan")
def create_focused_scan(params: dict):
    return _submit("focused_scan", params, run_focused_scan, supports_progress=True)


@app.post("/api/seed-repeats")
def create_seed_repeats(params: dict):
    return _submit("seed_repeats", params, run_seed_repeats)


@app.post("/api/grid-convergence")
def create_grid_convergence(params: dict):
    return _submit("grid_convergence", params, run_grid_convergence)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/api/jobs/{job_id}/download")
def download_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "complete":
        raise HTTPException(status_code=409, detail="Job is not complete")
    return JSONResponse(job["result"], headers={"Content-Disposition": f'attachment; filename="thi-{job["kind"]}-{job_id[:8]}.json"'})
