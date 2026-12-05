import json
import zipfile
from datetime import datetime
from pathlib import Path

import yaml

from carlyn_inference import config as config_module
from carlyn_inference.settings import Settings
from carlyn_inference.training import (ClassScore, Evaluation, TrainingRunner, build_dataset, eta_seconds, eval_batch,
                                       metrics_payload, remap_lines, remapped_valid, trainable_weights, training_fraction)

BASE_CLASSES = ["careta_soldar", "guantes", "lentes", "persona"]
JOB_CLASSES = ["careta_soldar", "guantes", "casco", "persona"]


def yolo_dataset(root: Path, names: list[str], splits: dict[str, dict[str, str]], layout="roboflow") -> Path:
    for split, images in splits.items():
        images_dir = root / split / "images" if layout == "roboflow" else root / "images" / split
        labels_dir = root / split / "labels" if layout == "roboflow" else root / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for name, label in images.items():
            (images_dir / f"{name}.jpg").write_bytes(b"jpeg")
            (labels_dir / f"{name}.txt").write_text(label, encoding="utf-8")
    (root / "data.yaml").write_text(yaml.safe_dump({"names": names}), encoding="utf-8")
    return root


def test_labels_are_translated_to_the_job_classes_by_name():
    lines = remap_lines("0 0.5 0.5 0.2 0.2\n2 0.1 0.1 0.1 0.1\n3 0.1 0.2 0.3 0.2 0.3 0.4 0.1 0.4\n", BASE_CLASSES,
                        {n: i for i, n in enumerate(JOB_CLASSES)})
    assert lines == ["0 0.500000 0.500000 0.200000 0.200000",     # careta_soldar keeps index 0
                     "3 0.200000 0.300000 0.200000 0.200000"]     # lentes is not in the job; the polygon becomes a box


def test_the_dataset_joins_the_base_and_the_platform_images(tmp_path):
    base = yolo_dataset(tmp_path / "base", BASE_CLASSES, {
        "train": {"b1": "1 0.5 0.5 0.1 0.1\n", "b2": "2 0.5 0.5 0.1 0.1\n", "b3": ""},
        "valid": {"b4": "3 0.5 0.5 0.2 0.6\n"},
    })
    platform = yolo_dataset(tmp_path / "plataforma", JOB_CLASSES, {
        "train": {"p1": "2 0.5 0.5 0.1 0.1\n"}, "valid": {"p2": "2 0.4 0.4 0.1 0.1\n3 0.4 0.5 0.2 0.5\n"},
    }, layout="ultralytics")

    counts = build_dataset(platform, base, JOB_CLASSES, tmp_path / "dataset")

    # b2 only had "lentes" (not in the job): left out, it would teach lentes as background. b3 is a background image.
    assert counts == {"train": 3, "valid": 2}
    out = tmp_path / "dataset"
    assert (out / "train" / "labels" / "base__b1.txt").read_text() == "1 0.500000 0.500000 0.100000 0.100000\n"
    assert (out / "train" / "labels" / "plataforma__p1.txt").read_text() == "2 0.500000 0.500000 0.100000 0.100000\n"
    assert yaml.safe_load((out / "data.yaml").read_text())["names"] == JOB_CLASSES

    # The current model (without casco) is measured on the same images with its own classes.
    data = remapped_valid(out, JOB_CLASSES, BASE_CLASSES, tmp_path / "actual")
    assert yaml.safe_load(data.read_text())["names"] == BASE_CLASSES
    assert (tmp_path / "actual" / "valid" / "labels" / "v__plataforma__p2.txt").read_text() == "3 0.400000 0.500000 0.200000 0.500000\n"


def test_metrics_compare_the_new_model_with_the_current_one():
    new = Evaluation(0.7, {"casco": ClassScore(0, 0.55), "guantes": ClassScore(0, 0.6)})
    current = Evaluation(0.62, {"guantes": ClassScore(0, 0.58)})
    payload = metrics_payload(new, current, {"casco": 12, "guantes": 30}, ["guantes", "casco"], 400, 90)
    assert payload["classes"] == [
        {"classCode": "guantes", "instances": 30, "newMap50": 0.6, "currentMap50": 0.58},
        {"classCode": "casco", "instances": 12, "newMap50": 0.55, "currentMap50": None},   # the current model does not know it
    ]
    assert (payload["newMap50"], payload["currentMap50"], payload["trainImages"]) == (0.7, 0.62, 400)


def test_an_exported_engine_is_retrained_from_its_pt(tmp_path):
    (tmp_path / "best.pt").write_bytes(b"pt")
    assert trainable_weights(str(tmp_path / "best_fp16_640_b8.engine")) == tmp_path / "best.pt"
    assert trainable_weights(str(tmp_path / "best.pt")) == tmp_path / "best.pt"


# ---- runner ----

class FakeService:
    def __init__(self, settings):
        self.settings = settings
        self.calls = []

    def pause_analysis(self):
        self.calls.append("pause")

    def resume_analysis(self):
        self.calls.append("resume")


class FakeApi:
    def __init__(self, zip_bytes: bytes, cancel_at_epoch: int | None = None):
        self.zip_bytes, self.cancel_at_epoch = zip_bytes, cancel_at_epoch
        self.progress, self.result, self.failed = [], None, None

    def download_training_dataset(self, job_id, target):
        Path(target).write_bytes(self.zip_bytes)

    def training_progress(self, job_id, stage, epoch):
        self.progress.append((stage, epoch))
        return self.cancel_at_epoch is not None and stage == "Training" and epoch >= self.cancel_at_epoch

    def training_result(self, job_id, version, metrics):
        self.result = (version, metrics)

    def training_failed(self, job_id, error):
        self.failed = error


def platform_zip(tmp_path: Path, epochs=3) -> bytes:
    root = yolo_dataset(tmp_path / "zip", JOB_CLASSES, {"train": {"a": "2 0.5 0.5 0.1 0.1\n"}, "valid": {"b": "2 0.5 0.5 0.1 0.1\n"}})
    (root / "job.json").write_text(json.dumps({"epochs": epochs, "classes": JOB_CLASSES}))
    target = tmp_path / "plataforma.zip"
    with zipfile.ZipFile(target, "w") as z:
        for file in root.rglob("*"):
            if file.is_file():
                z.write(file, file.relative_to(root).as_posix())
    return target.read_bytes()


def make_runner(tmp_path, api, fail=False, snapshots=None):
    (tmp_path / "models").mkdir()
    (tmp_path / "current.pt").write_bytes(b"pt")
    settings = Settings(model_path=str(tmp_path / "current.pt"), models_dir=str(tmp_path / "models"), training_base_dataset="")
    service = FakeService(settings)
    trained = []

    def trainer(weights, data_yaml, epochs, project, name, s, on_progress):
        if fail:
            raise RuntimeError("CUDA out of memory")
        for epoch in range(1, epochs + 1):
            if not on_progress(epoch, 1, 2, False):
                break
            if snapshots is not None:
                snapshots.append(runner.status()["progress"])
            if not on_progress(epoch, 2, 2, False) or not on_progress(epoch, 2, 2, True):
                break
        trained.append((weights, yaml.safe_load(Path(data_yaml).read_text())["names"]))
        return project / name / "weights" / "best.pt"

    def evaluator(weights, data_yaml, s):
        names = yaml.safe_load(Path(data_yaml).read_text())["names"]
        return Evaluation(0.5, {n: ClassScore(0, 0.5) for n in names})

    ticks = iter(range(0, 10_000, 60))   # every call to the monotonic clock advances one minute
    runner = TrainingRunner(service, api, trainer=trainer, evaluator=evaluator, classes_of=lambda path: BASE_CLASSES,
                            clock=lambda: datetime(2026, 12, 5, 18, 30), monotonic=lambda: next(ticks))
    return runner, service, trained


def test_a_job_pauses_the_analysis_trains_and_reports_the_new_model(tmp_path):
    api = FakeApi(platform_zip(tmp_path))
    runner, service, trained = make_runner(tmp_path, api)

    assert runner.start("job-1")
    assert runner.start("job-1")               # the same job twice: already running, not an error
    runner.join(10)

    assert service.calls == ["pause", "resume"]
    assert trained == [(tmp_path / "current.pt", JOB_CLASSES)]
    assert api.progress == [("Preparing", 0), ("Training", 0), ("Training", 1), ("Training", 2), ("Training", 3), ("Evaluating", 3)]
    version, metrics = api.result
    assert version == "epp_p20261205_1830"
    assert [c["classCode"] for c in metrics["classes"]] == JOB_CLASSES
    assert next(c for c in metrics["classes"] if c["classCode"] == "casco") == \
        {"classCode": "casco", "instances": 1, "newMap50": 0.5, "currentMap50": None}
    assert not (tmp_path / "models" / "_jobs" / "job-1").exists()       # the work folder is removed


def test_a_cancelled_job_stops_and_resumes_the_analysis(tmp_path):
    api = FakeApi(platform_zip(tmp_path, epochs=10), cancel_at_epoch=2)
    runner, service, _ = make_runner(tmp_path, api)
    runner.start("job-2")
    runner.join(10)
    assert service.calls == ["pause", "resume"]
    assert api.result is None and api.failed is None
    assert max(e for s, e in api.progress if s == "Training") == 2


def test_a_failed_job_is_reported_and_the_analysis_resumes(tmp_path):
    api = FakeApi(platform_zip(tmp_path))
    runner, service, _ = make_runner(tmp_path, api, fail=True)
    runner.start("job-3")
    runner.join(10)
    assert service.calls == ["pause", "resume"]
    assert api.failed == "RuntimeError: CUDA out of memory"
    assert not runner.running and runner.start("job-4")                  # a new job can start
    runner.join(10)


def test_the_status_lists_the_classes_of_the_current_model(tmp_path):
    runner, _, _ = make_runner(tmp_path, FakeApi(b""))
    status = runner.status()
    assert status == {"running": False, "jobId": None, "stage": None, "epoch": 0, "modelVersion": "current", "modelClasses": BASE_CLASSES,
                      "progress": None}


def test_the_active_model_and_the_pause_restart_the_cameras(tmp_path):
    from test_service import CONFIG, FakeApi as ServiceApi, FakeWorker
    from carlyn_inference.service import InferenceService

    weights = tmp_path / "models" / "epp_p1" / "weights"
    weights.mkdir(parents=True)
    (weights / "best.pt").write_bytes(b"pt")
    service = InferenceService(Settings(ingest_api_key="k", models_dir=str(tmp_path / "models")), api=ServiceApi().client(),
                               worker_factory=FakeWorker)
    service.refresh_config()
    first = service.workers["cam-1"]

    with_model = json.loads(json.dumps(CONFIG))
    with_model["model"]["activeVersion"] = "epp_p1"
    service.apply(config_module.parse(with_model))
    assert first.stopped and service.settings.model_version == "epp_p1"

    service.pause_analysis()
    assert "cam-1" in service.workers["cam-1"].settings.view_only_cameras
    service.resume_analysis()
    assert "cam-1" not in service.settings.view_only_cameras and service.settings.model_version == "epp_p1"

    missing = json.loads(json.dumps(CONFIG))
    missing["model"]["activeVersion"] = "epp_p9"                  # not on this node: keeps MODEL_PATH
    service.apply(config_module.parse(missing))
    assert service.settings.model_path == service.base_settings.model_path


def test_training_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    from test_service import make_service
    from carlyn_inference.server import create_app

    class Runner:
        def __init__(self):
            self.started, self.cancelled = [], []

        def start(self, job_id):
            self.started.append(job_id)
            return len(self.started) == 1

        def cancel(self, job_id):
            self.cancelled.append(job_id)
            return True

        def status(self):
            return {"running": bool(self.started), "jobId": None, "modelVersion": "epp_v5", "modelClasses": ["guantes"]}

    runner, key = Runner(), {"X-Internal-Key": "secret"}
    client = TestClient(create_app(make_service(), "secret", runner))
    assert client.post("/training/j1").status_code == 401
    assert client.post("/training/j1", headers=key).status_code == 202
    assert client.post("/training/j2", headers=key).status_code == 409          # one job at a time
    assert client.post("/training/j1/cancel", headers=key).json() == {"cancelled": True}
    assert client.get("/training/status", headers=key).json()["modelClasses"] == ["guantes"]

    without = TestClient(create_app(make_service(), "secret"))
    assert without.post("/training/j1", headers=key).status_code == 503


def test_training_fraction_counts_the_batches_of_every_epoch():
    assert training_fraction(1, 4, 0, 10) == 0
    assert training_fraction(1, 4, 5, 10) == 0.125
    assert training_fraction(3, 4, 10, 10) == 0.75
    assert training_fraction(4, 4, 99, 10) == 1
    assert training_fraction(0, 0, 0, 0) == 0


def test_eta_waits_for_enough_progress_and_scales_the_elapsed_time():
    assert eta_seconds(10, 0.001) is None
    assert eta_seconds(600, 0.25) == 1800
    assert eta_seconds(60, 0.005) == 11940
    assert eta_seconds(100, 1) == 0


def test_validation_batch_when_the_training_batch_is_automatic():
    assert eval_batch(-1) == 8
    assert eval_batch(4) == 4


def test_the_status_shows_the_batch_progress_and_the_time_left(tmp_path):
    api = FakeApi(platform_zip(tmp_path, epochs=2))
    snapshots = []
    runner, _, _ = make_runner(tmp_path, api, snapshots=snapshots)
    runner.start("job-1")
    runner.join(10)
    first = snapshots[0]
    assert first["stage"] == "Training" and first["epoch"] == 1 and first["batch"] == 1 and first["batches"] == 2
    assert first["epochs"] == 2 and first["percent"] == 25.0
    assert first["etaSeconds"] is not None and first["etaSeconds"] > 0
    assert snapshots[1]["epoch"] == 2 and snapshots[1]["percent"] == 75.0
    assert runner.status()["progress"] is None   # finished
