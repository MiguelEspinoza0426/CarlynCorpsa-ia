"""Orchestrator: downloads the configuration from the API, starts/stops camera workers and sends heartbeats."""
import logging
import threading
from dataclasses import replace
from pathlib import Path

import httpx

from . import config as config_module
from .api_client import ApiClient, Outbox
from .config import NodeConfig
from .gpu import GPU
from .settings import Settings
from .worker import CameraWorker

log = logging.getLogger(__name__)


def _release_gpu_memory() -> None:
    """Stopped workers drop their models; the cached CUDA blocks go back to the training (best effort)."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - torch is optional in tests
        pass


class InferenceService:
    def __init__(self, settings: Settings, api: ApiClient | None = None, worker_factory=CameraWorker):
        # `settings` as configured; `self.settings` is what the workers run with (active model, paused analysis).
        self.base_settings = settings
        self.settings = settings
        self.analysis_paused = False
        self.api = api or ApiClient(settings.api_base_url, settings.ingest_api_key)
        self.outbox = Outbox(self.api)
        self.worker_factory = worker_factory
        self.workers: dict[str, CameraWorker] = {}
        self.config: NodeConfig | None = None
        self._etag: str | None = None
        self._reload = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.last_config_error: str | None = None

    # ---- lifecycle ----

    def start(self) -> None:
        self.outbox.start()
        threading.Thread(target=self._config_loop, daemon=True, name="config").start()
        threading.Thread(target=self._heartbeat_loop, daemon=True, name="heartbeat").start()

    def stop(self) -> None:
        self._stop.set()
        self._reload.set()
        with self._lock:
            for worker in self.workers.values():
                worker.stop()
        self.outbox.stop()

    def request_reload(self) -> None:
        self._reload.set()

    # ---- configuration ----

    def _config_loop(self) -> None:
        while not self._stop.is_set():
            self.refresh_config()
            self._reload.wait(self.settings.config_poll_sec)
            self._reload.clear()

    def refresh_config(self) -> bool:
        """Fetches the configuration (ETag) and applies it. Returns True if it changed."""
        try:
            status, data, etag = self.api.get_config(self._etag)
            self.last_config_error = None
        except httpx.HTTPError as ex:
            self.last_config_error = str(ex)
            log.warning("Could not download the configuration: %s", ex)
            return False
        if status == 304:
            return False
        self._etag = etag
        self.apply(config_module.parse(data))
        return True

    def effective_settings(self, node: NodeConfig) -> Settings:
        """The node settings with the platform's active model and, while training, every camera as plain live video."""
        settings = self.base_settings
        if node.active_model:
            weights = Path(settings.models_dir) / node.active_model / "weights" / "best.pt"
            if weights.is_file():
                settings = replace(settings, model_path=str(weights))
            else:
                log.error("The active model %s is not in %s: keeping %s", node.active_model, weights.parent, settings.model_version)
        if self.analysis_paused:
            settings = replace(settings, view_only_cameras=settings.view_only_cameras | {c.id for c in node.cameras})
        return settings

    def pause_analysis(self) -> None:
        """Training: the cameras keep their live video without detection, and the GPU is left free."""
        self.analysis_paused = True
        if self.config is not None:
            self.apply(self.config)

    def resume_analysis(self) -> None:
        self.analysis_paused = False
        if self.config is not None:
            self.apply(self.config)

    def apply(self, node: NodeConfig) -> None:
        with self._lock:
            self.config = node
            settings = self.effective_settings(node)
            if settings != self.settings:
                # Another model or the analysis paused/resumed: every worker restarts with the new settings.
                log.info("Restarting the cameras: model %s%s", settings.model_version, " (analysis paused)" if self.analysis_paused else "")
                for camera_id in list(self.workers):
                    self.workers.pop(camera_id).stop()
                    GPU.forget(camera_id)
                self.settings = settings
                _release_gpu_memory()
            wanted = {c.id: c for c in node.cameras}
            self.outbox.set_active({c.id: frozenset(z.id for z in c.zones) for c in node.cameras})
            for camera_id in list(self.workers):
                if camera_id not in wanted:
                    log.info("Stopping camera %s (removed or disabled)", self.workers[camera_id].camera.name)
                    self.workers.pop(camera_id).stop()
                    GPU.forget(camera_id)
            for camera in node.cameras:
                worker = self.workers.get(camera.id)
                # The source, the rate, the inference block and the dataset capture are fixed when a worker starts:
                # changing them restarts it.
                if worker is not None and (worker.camera.source_key != camera.source_key or worker.camera.target_fps != camera.target_fps
                                           or worker.camera.inference != camera.inference
                                           or worker.camera.dataset_capture != camera.dataset_capture):
                    worker.stop()
                    worker = None
                if worker is None:
                    log.info("Starting camera %s", camera.name)
                    worker = self.workers[camera.id] = self.worker_factory(camera, node, self.settings, self.outbox)
                    worker.start()
                else:
                    worker.update_camera(camera, node)

    # ---- heartbeat and queries ----

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.settings.heartbeat_sec):
            try:
                self.api.heartbeat(self.settings.model_version, self.camera_statuses())
            except httpx.HTTPError as ex:
                log.warning("Heartbeat failed: %s", ex)

    def camera_statuses(self) -> list[dict]:
        with self._lock:
            return [w.heartbeat() for w in self.workers.values()]

    def worker(self, camera_id: str) -> CameraWorker | None:
        with self._lock:
            return self.workers.get(camera_id)
