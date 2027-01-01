import io
import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from . import pipeline
from .gpu import Gpu, ModelError, free_vram_mb
from .store import Store

MAX_IMAGES = 4
MAX_IMAGE_BYTES = 20_000_000

# shortcut: one in-memory queue for one GPU, use a real queue when there is more than one replica
lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = Store(Path(os.environ.get("DATA_DIR", "/data")))
    app.state.gpu = Gpu(json.loads(Path(os.environ.get("REGISTRY", "/config/models.json")).read_text()))
    yield
    app.state.gpu.stop()


app = FastAPI(title="gpu-relay", lifespan=lifespan)


def to_png(upload: UploadFile) -> bytes:
    data = upload.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"{upload.filename} is larger than 20 MB")
    try:
        img = Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"]).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise HTTPException(400, f"{upload.filename} is not a readable PNG, JPEG or WebP image") from e
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def require_session(sid: str) -> None:
    if not app.state.store.has_session(sid):
        raise HTTPException(404, "unknown session")


@app.post("/run")
def run(prompt: str = Form(min_length=1, max_length=12_000), session_id: str | None = Form(None),
        images: list[UploadFile] = File([])):
    if len(images) > MAX_IMAGES:
        raise HTTPException(400, f"at most {MAX_IMAGES} images per request")
    if session_id:
        require_session(session_id)
    pngs = [to_png(i) for i in images]
    with lock:
        sid = session_id or app.state.store.new_session()
        try:
            return pipeline.run(app.state.store, app.state.gpu, sid, prompt, pngs)
        except pipeline.PlanError as e:
            raise HTTPException(422, {"session_id": sid, "error": str(e)}) from e
        except ModelError as e:
            raise HTTPException(502, {"session_id": sid, "error": str(e)}) from e


@app.get("/sessions/{sid}")
def session(sid: str):
    require_session(sid)
    store = app.state.store
    runs = [r | {"plan": json.loads(r["plan"]) if r["plan"] else None} for r in store.runs(sid)]
    return {"session_id": sid, "runs": runs, "artifacts": [pipeline.view(a) for a in store.artifacts(sid)]}


@app.get("/sessions/{sid}/images/{name}")
def image(sid: str, name: str):
    a = app.state.store.artifact(sid, name)
    if not a or a["kind"] != "image":
        raise HTTPException(404, "unknown image")
    return FileResponse(app.state.store.image_path(sid, name), media_type="image/png")


@app.get("/status")
def status():
    return {"active_model": app.state.gpu.active, "free_vram_mb": free_vram_mb(), "busy": lock.locked()}


@app.get("/healthz")
def healthz():
    return "ok"
