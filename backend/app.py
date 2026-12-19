"""FastAPI server: upload media + reference, pick a model, run replacement.

Run:  python -m backend.app   ->  http://localhost:8000
"""
from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import base64

import cv2

from . import firefly
from .analyze import analyze_video
from .avatar3d import ASSETS_DIR, VERSION_TYPES, build_avatar, list_engines
from .models.registry import list_models
from .pipeline import is_video, run_job, stylize_image
from .stylizers import get_stylizer, list_styles

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"
for d in (UPLOADS, OUTPUTS):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Subject Swap POC")


@app.middleware("http")
async def no_cache(request, call_next):
    """POC dev convenience: never cache HTML/JS/CSS so edits show up on reload."""
    response = await call_next(request)
    if request.url.path.endswith((".html", ".js", ".css")) or request.url.path == "/":
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


# in-memory job store (POC only; use a real queue/db for production)
JOBS: dict[str, dict] = {}


def _save_upload(upload: UploadFile, dest_dir: Path) -> Path:
    suffix = Path(upload.filename or "").suffix or ".bin"
    path = dest_dir / f"{uuid.uuid4().hex}{suffix}"
    with open(path, "wb") as f:
        f.write(upload.file.read())
    return path


def _run_async(job_id: str, model: str, in_path: str, ref_path: str, out_path: str, options: dict):
    JOBS[job_id]["status"] = "running"

    def progress(i: int):
        JOBS[job_id]["frame"] = i

    try:
        run_job(model, in_path, ref_path, out_path, options=options, progress=progress)
        JOBS[job_id]["status"] = "done"
        JOBS[job_id]["output"] = f"/api/result/{job_id}"
    except Exception as e:  # surface the reason to the UI
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["error"] = str(e)


@app.get("/api/models")
def api_models():
    return list_models()


@app.get("/api/styles")
def api_styles():
    return list_styles()


@app.post("/api/stylize")
async def api_stylize(style: str = Form(...), reference: UploadFile = None):
    """Generate the avatar preview: stylized version of the reference face."""
    if reference is None:
        raise HTTPException(400, "'reference' file is required.")
    ref_path = _save_upload(reference, UPLOADS)
    out_path = OUTPUTS / f"avatar_{uuid.uuid4().hex}.png"
    try:
        stylize_image(str(ref_path), style, str(out_path))
    except Exception as e:
        raise HTTPException(400, str(e))
    return FileResponse(str(out_path), media_type="image/png")


@app.get("/api/engines")
def api_engines():
    return {"engines": list_engines(), "versions": VERSION_TYPES,
            "firefly": firefly.available()[0]}


@app.post("/api/firefly")
def api_firefly(prompt: str = Form(...)):
    """Generate a base person image from a text prompt via Adobe Firefly."""
    ok, reason = firefly.available()
    if not ok:
        raise HTTPException(400, reason)
    try:
        img = firefly.generate_image(prompt)
    except Exception as e:
        raise HTTPException(400, str(e))
    # save so it can be reused as the reference for the 3D build
    fname = f"firefly_{uuid.uuid4().hex}.png"
    with open(UPLOADS / fname, "wb") as f:
        f.write(img)
    return {"dataUrl": "data:image/png;base64," + base64.b64encode(img).decode(),
            "file": fname}


def _run_build(job_id: str, ref_path: str, version: str):
    import numpy as np
    from .avatar3d import build_local_turntable, get_builder

    JOBS[job_id]["status"] = "running"
    steps = []
    try:
        img = cv2.imread(ref_path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Could not read the reference image.")

        # 1) Firefly (optional): photo -> clean 3D-avatar-style image
        if firefly.available()[0]:
            try:
                png = firefly.generate_avatar_image(cv2.imencode(".png", img)[1].tobytes(), version)
                arr = cv2.imdecode(np.frombuffer(png, "uint8"), cv2.IMREAD_COLOR)
                if arr is not None:
                    img = arr
                    steps.append("Firefly generated a 3D-style image")
            except Exception as e:
                steps.append(f"Firefly skipped ({e})")

        # 2) photo -> 3D avatar. Prefer a rigged cloud provider (poseable);
        #    otherwise build a real 3D mesh locally with TripoSR (rotatable).
        avsdk = get_builder("avatarsdk")
        if avsdk.available()[0]:
            res = avsdk.build(cv2.cvtColor(img, cv2.COLOR_BGR2BGRA), "realistic")
            JOBS[job_id].update(status="done", model_url=res.get("model_url"),
                                rigged=True, steps=steps + ["AvatarSDK built a rigged 3D avatar"])
        else:
            JOBS[job_id]["stage"] = "Rendering your 3D avatar turntable with TripoSR…"
            frames = build_local_turntable(img, version)
            JOBS[job_id].update(status="done", frames=frames, rigged=False,
                                steps=steps + ["Rendered a recognizable 3D turntable locally with TripoSR"])
    except Exception as e:
        JOBS[job_id].update(status="error", error=str(e), steps=steps)


@app.post("/api/build_avatar")
def api_build_avatar(version: str = Form("realistic"), reference: UploadFile = None):
    """Start the avatar build as a background job (TripoSR can take minutes)."""
    if reference is None:
        raise HTTPException(400, "A reference photo is required.")
    ref_path = _save_upload(reference, UPLOADS)
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {"status": "queued", "stage": "Preparing…"}
    threading.Thread(target=_run_build, args=(job_id, str(ref_path), version), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/build_status/{job_id}")
def api_build_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job")
    return job


@app.get("/api/asset/{fname}")
def api_asset(fname: str):
    """Serve a generated 3D model (e.g. AvatarSDK GLB)."""
    safe = os.path.basename(fname)
    path = os.path.join(ASSETS_DIR, safe)
    if not os.path.exists(path):
        raise HTTPException(404, "asset not found")
    return FileResponse(path, media_type="model/gltf-binary")


@app.post("/api/build3d")
def api_build3d(
    engine: str = Form("cutout"),
    version: str = Form("realistic"),
    reference_file: str = Form(""),   # a prior Firefly image (filename in uploads)
    reference: UploadFile = None,
):
    """Step 1: build the 3D avatar from an uploaded photo or a Firefly image."""
    if reference_file:
        ref_path = UPLOADS / os.path.basename(reference_file)
        if not ref_path.exists():
            raise HTTPException(400, "referenced Firefly image not found; regenerate it.")
    elif reference is not None:
        ref_path = _save_upload(reference, UPLOADS)
    else:
        raise HTTPException(400, "Provide an uploaded photo or a Firefly image.")
    img = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not read the reference image.")
    try:
        return build_avatar(img, engine, version)
    except NotImplementedError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/avatars")
async def api_avatars(reference: UploadFile = None):
    """Step 1: build every available avatar version from one reference photo.

    Returns each version as a base64 PNG data URL so the 3D slider can show them
    without extra round-trips.
    """
    if reference is None:
        raise HTTPException(400, "'reference' file is required.")
    ref_path = _save_upload(reference, UPLOADS)
    img = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not read the reference image.")

    avatars = []
    for meta in list_styles():
        if not meta["available"]:
            continue
        try:
            styled = get_stylizer(meta["name"]).stylize(img)
            ok, buf = cv2.imencode(".png", styled)
            if not ok:
                continue
            data = base64.b64encode(buf.tobytes()).decode("ascii")
            avatars.append({
                "name": meta["name"],
                "label": meta["label"],
                "dataUrl": f"data:image/png;base64,{data}",
            })
        except Exception:
            continue  # skip a style that fails rather than break the whole set
    if not avatars:
        raise HTTPException(500, "No avatar versions could be generated.")
    return {"avatars": avatars}


@app.post("/api/analyze")
def api_analyze(input: UploadFile = None):
    """Step 2: lightweight context analysis of the reference video."""
    if input is None:
        raise HTTPException(400, "'input' video is required.")
    in_path = _save_upload(input, UPLOADS)
    if not is_video(str(in_path)):
        raise HTTPException(400, "Please upload a video file to analyze.")
    try:
        return analyze_video(str(in_path))
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/replace")
async def api_replace(
    model: str = Form(...),
    swap_all_faces: bool = Form(False),
    style: str = Form("original"),
    stylize_output: bool = Form(False),
    prompt: str = Form(""),
    input: UploadFile = None,
    reference: UploadFile = None,
):
    if input is None or reference is None:
        raise HTTPException(400, "Both 'input' and 'reference' files are required.")

    in_path = _save_upload(input, UPLOADS)
    ref_path = _save_upload(reference, UPLOADS)

    out_ext = ".mp4" if is_video(str(in_path)) else ".png"
    job_id = uuid.uuid4().hex
    out_path = OUTPUTS / f"{job_id}{out_ext}"

    JOBS[job_id] = {
        "status": "queued",
        "kind": "video" if is_video(str(in_path)) else "image",
        "output": None,
        "error": None,
        "frame": 0,
    }

    options = {
        "swap_all_faces": swap_all_faces,
        "style": style,
        "stylize_output": stylize_output,
        "prompt": prompt,
    }
    t = threading.Thread(
        target=_run_async,
        args=(job_id, model, str(in_path), str(ref_path), str(out_path), options),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
def api_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job")
    return job


@app.get("/api/result/{job_id}")
def api_result(job_id: str):
    job = JOBS.get(job_id)
    if not job or job["status"] != "done":
        raise HTTPException(404, "result not ready")
    matches = list(OUTPUTS.glob(f"{job_id}.*"))
    if not matches:
        raise HTTPException(404, "result file missing")
    return FileResponse(str(matches[0]))


# serve the static frontend at /
FRONTEND = ROOT / "frontend"
app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=False)
