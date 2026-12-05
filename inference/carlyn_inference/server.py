"""HTTP endpoints used by the .NET API: health, snapshot, MJPEG stream, source discovery, configuration reload and
the captured datasets (DATASET_CAPTURE) to download them from the platform."""
import asyncio
import hmac
import os
import tempfile
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import FileResponse, StreamingResponse
from starlette.background import BackgroundTask

from . import dataset_capture

from .drawing import encode_jpeg
from .service import InferenceService
from .sources import window as window_source

BOUNDARY = "frame"


def create_app(service: InferenceService, internal_key: str, training=None) -> FastAPI:
    """`training`: the node's TrainingRunner (None: the training endpoints answer that this node does not train)."""
    app = FastAPI(title="CARLYNCORPSA - servicio de inferencia", version="1.0")

    def require_key(x_internal_key: str = Header(default="")) -> None:
        if internal_key and not hmac.compare_digest(x_internal_key, internal_key):
            raise HTTPException(status_code=401, detail="X-Internal-Key inválida")

    def worker_or_404(camera_id: str):
        worker = service.worker(camera_id)
        if worker is None:
            raise HTTPException(status_code=404, detail="La cámara no está activa en este nodo")
        return worker

    @app.get("/health")
    def health():
        statuses = service.camera_statuses()
        return {
            "status": "ok" if service.config is not None else "starting",
            "nodeId": service.config.node_id if service.config else None,
            "modelVersion": service.settings.model_version,
            "configError": service.last_config_error,
            "pendingUploads": service.outbox.pending(),
            "cameras": {s["cameraId"]: s["status"] for s in statuses},
        }

    @app.get("/cameras/{camera_id}/snapshot.jpg", dependencies=[Depends(require_key)])
    def snapshot(camera_id: str):
        jpeg = worker_or_404(camera_id).snapshot_jpeg()
        if jpeg is None:
            raise HTTPException(status_code=404, detail="Aún no hay imagen de la cámara")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/cameras/{camera_id}/stream.mjpeg", dependencies=[Depends(require_key)])
    async def stream(camera_id: str):
        worker = worker_or_404(camera_id)

        async def frames():
            last = None
            # Frames are rendered only while somebody watches, at the stream rate (not the analysis rate).
            with worker.stream.watching():
                while True:
                    jpeg = worker.stream.latest_jpeg
                    if jpeg is not None and jpeg is not last:
                        last = jpeg
                        yield b"--" + BOUNDARY.encode() + b"\r\nContent-Type: image/jpeg\r\nContent-Length: " + \
                            str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                    # Polling twice per frame keeps the delivery close to the render rate.
                    await asyncio.sleep(1 / (2 * worker.stream.fps))

        return StreamingResponse(frames(), media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/sources/windows", dependencies=[Depends(require_key)])
    def windows():
        """Desktop windows of this PC that can be used as a camera source (e.g. Hik-Connect, iVMS-4200)."""
        return window_source.list_windows()

    @app.get("/sources/window-preview.jpg", dependencies=[Depends(require_key)])
    def window_preview(title: str = Query(min_length=1, max_length=200)):
        """Whole inner area of a window, to choose the region of one camera. Admin only and never stored."""
        frame = window_source.capture(title)
        if frame is None:
            raise HTTPException(status_code=404, detail=f"La ventana '{title}' no está visible en el equipo de inferencia")
        return Response(encode_jpeg(frame, 85), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def capture_of(folder: str):
        """The running capture that writes to `folder`, if any."""
        for worker in list(service.workers.values()):
            capture = getattr(worker, "dataset", None)
            if capture is not None and capture.folder.name == folder:
                return worker, capture
        return None, None

    def day_or_404(folder: str, day: str) -> Path:
        path = dataset_capture.day_folder(Path(service.settings.dataset_dir), folder, day)
        if path is None or not dataset_capture.day_images(path, day):
            raise HTTPException(status_code=404, detail="No hay cuadros capturados de esa cámara en ese día")
        return path

    @app.get("/dataset/days", dependencies=[Depends(require_key)])
    def dataset_days():
        """Captured days per camera folder, newest first, with the camera of the platform when it is active."""
        days = dataset_capture.list_days(Path(service.settings.dataset_dir))
        for item in days:
            worker, _ = capture_of(item["folder"])
            item["cameraId"] = worker.camera.id if worker else None
            item["cameraName"] = worker.camera.name if worker else None
        return {"capturing": sorted(w.camera.name for w in service.workers.values() if getattr(w, "dataset", None)),
                "days": days}

    @app.get("/dataset/{folder}/{day}.zip", dependencies=[Depends(require_key)])
    def dataset_day_zip(folder: str, day: str):
        path = day_or_404(folder, day)
        # Built in a temporary file: a day can weigh hundreds of MB and the platform may download it slowly.
        handle, name = tempfile.mkstemp(suffix=".zip", prefix="dataset_")
        os.close(handle)
        try:
            dataset_capture.write_day_zip(path, day, name)
        except Exception:
            os.unlink(name)
            raise
        return FileResponse(name, media_type="application/zip", filename=f"{folder}_{day}.zip",
                            background=BackgroundTask(os.unlink, name))

    @app.delete("/dataset/{folder}/{day}", dependencies=[Depends(require_key)])
    def dataset_day_delete(folder: str, day: str):
        path = day_or_404(folder, day)
        deleted = dataset_capture.delete_day(path, day)
        _, capture = capture_of(folder)
        if capture is not None:
            capture.recount()   # a full capture resumes
        return {"deleted": deleted}

    # ---- training (Parámetros › Entrenamiento) ----

    @app.get("/training/status", dependencies=[Depends(require_key)])
    def training_status():
        return training.status() if training is not None else {"running": False, "jobId": None, "modelVersion": service.settings.model_version,
                                                               "modelClasses": []}

    @app.post("/training/{job_id}", status_code=202, dependencies=[Depends(require_key)])
    def training_start(job_id: str):
        if training is None:
            raise HTTPException(status_code=503, detail="Este nodo no entrena modelos")
        if not training.start(job_id):
            raise HTTPException(status_code=409, detail="El nodo ya está entrenando otro modelo")
        return {"started": True}

    @app.post("/training/{job_id}/cancel", status_code=202, dependencies=[Depends(require_key)])
    def training_cancel(job_id: str):
        return {"cancelled": training is not None and training.cancel(job_id)}

    @app.post("/config/reload", status_code=202, dependencies=[Depends(require_key)])
    def reload():
        service.request_reload()
        return {"reloading": True}

    return app
