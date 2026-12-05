"""Retraining of the EPP model started from the platform (Parámetros › Entrenamiento).

The API asks for a job (POST /training/{id}); the runner, in a background thread:
1. reports `Preparing`, downloads the labeled images of the platform (YOLO, train/ and valid/) and pauses the
   analysis: the cameras keep their live video, the GPU is left to the training;
2. builds the dataset: the base dataset of the node (TRAINING_BASE_DATASET, the unified public + company images)
   with its labels renamed to the classes of the job, plus the platform images. Images are hard links, not copies;
3. fine-tunes the model the node is using, reporting each epoch (the answer says whether the job was cancelled);
4. measures the new model and the current one on the same validation images (mAP@0.5 per class). The current
   model is measured with the labels translated to its own classes, so a class it does not know scores nothing;
5. reports the result: the weights stay in MODELS_DIR/<version>/weights/best.pt until an administrator activates them;
6. always resumes the analysis, also after an error or a cancellation.
"""
import logging
import os
import shutil
import threading
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import yaml

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = (("train", "train"), ("valid", "valid"), ("val", "valid"))   # base dataset folder -> split


class TrainingCancelled(Exception):
    """The job was cancelled from the platform."""


@dataclass(frozen=True)
class ClassScore:
    instances: int
    map50: float


@dataclass(frozen=True)
class Evaluation:
    map50: float
    classes: dict[str, ClassScore]


# ---------- pure helpers (tested) ----------

def read_names(data_yaml: Path) -> list[str]:
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


def remap_lines(text: str, source_names: list[str], target_index: dict[str, int]) -> list[str]:
    """YOLO lines with the class index translated by name; classes the target does not have are dropped.
    Polygons are reduced to their box."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        name = source_names[cls] if 0 <= cls < len(source_names) else None
        if name not in target_index:
            continue
        values = [float(v) for v in parts[1:]]
        if len(values) != 4:
            xs, ys = values[0::2], values[1::2]
            values = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
        out.append(f"{target_index[name]} " + " ".join(f"{v:.6f}" for v in values))
    return out


def link(source: Path, target: Path) -> None:
    """Hard link (no extra disk space); a copy when the folders are on different drives."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def add_split(images_dir: Path, labels_dir: Path, source_names: list[str], target_names: list[str], out_split: Path,
              prefix: str) -> int:
    """Adds one split of a YOLO dataset to `out_split` (images/ and labels/) with the labels translated to `target_names`.

    An image whose labels were all dropped is left out: it may show those objects, and it would teach them as background.
    """
    index = {name: i for i, name in enumerate(target_names)}
    (out_split / "images").mkdir(parents=True, exist_ok=True)
    (out_split / "labels").mkdir(parents=True, exist_ok=True)
    added = 0
    for image in sorted(images_dir.iterdir()) if images_dir.is_dir() else []:
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = labels_dir / f"{image.stem}.txt"
        original = label.read_text(encoding="utf-8") if label.is_file() else ""
        lines = remap_lines(original, source_names, index)
        if original.strip() and not lines:
            continue
        name = f"{prefix}__{image.stem}"
        link(image, out_split / "images" / f"{name}{image.suffix}")
        (out_split / "labels" / f"{name}.txt").write_text("".join(f"{l}\n" for l in lines), encoding="utf-8")
        added += 1
    return added


def split_dirs(root: Path, split: str) -> tuple[Path, Path] | None:
    """images/ and labels/ of a split, in the Roboflow (train/images) or Ultralytics (images/train) layout."""
    for images, labels in ((root / split / "images", root / split / "labels"), (root / "images" / split, root / "labels" / split)):
        if images.is_dir():
            return images, labels
    return None


def build_dataset(platform_dir: Path, base_dir: Path | None, classes: list[str], out: Path) -> dict[str, int]:
    """The training dataset: base dataset (if any) + platform images, all with the job's classes. Returns images per split."""
    if out.exists():
        shutil.rmtree(out)
    counts: Counter = Counter()
    sources = [(platform_dir, "plataforma")] + ([(base_dir, "base")] if base_dir and base_dir.is_dir() else [])
    for root, prefix in sources:
        names = read_names(root / "data.yaml")
        for folder, split in SPLITS:
            dirs = split_dirs(root, folder)
            if dirs:
                counts[split] += add_split(*dirs, names, classes, out / split, prefix)
    write_data_yaml(out, classes)
    return dict(counts)


def read_job(platform_dir: Path) -> dict:
    """job.json of the platform ZIP: epochs and classes of the job."""
    import json
    return json.loads((platform_dir / "job.json").read_text(encoding="utf-8"))


def write_data_yaml(root: Path, classes: list[str]) -> Path:
    data = root / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(root), "train": "train/images", "val": "valid/images", "nc": len(classes),
                                    "names": list(classes)}, allow_unicode=True), encoding="utf-8")
    return data


def remapped_valid(dataset: Path, classes: list[str], model_classes: list[str], out: Path) -> Path:
    """The validation split translated to another model's classes (to measure the current model on the same images)."""
    if out.exists():
        shutil.rmtree(out)
    add_split(dataset / "valid" / "images", dataset / "valid" / "labels", classes, model_classes, out / "valid", "v")
    write_data_yaml(out, model_classes)
    # Ultralytics needs a train entry: the validation images serve, nothing is trained with them.
    (out / "data.yaml").write_text((out / "data.yaml").read_text(encoding="utf-8").replace("train: train/images", "train: valid/images"),
                                   encoding="utf-8")
    return out / "data.yaml"


def instances(labels_dir: Path, classes: list[str]) -> dict[str, int]:
    counts: Counter = Counter()
    for label in labels_dir.glob("*.txt"):
        for line in label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[classes[int(line.split()[0])]] += 1
    return {name: counts.get(name, 0) for name in classes}


def metrics_payload(new: Evaluation, current: Evaluation | None, counts: dict[str, int], classes: list[str],
                    train_images: int, valid_images: int) -> dict:
    """Body of POST /api/ingest/training/{id}/result (`metrics`)."""
    def current_score(name):
        if current is None or name not in current.classes:
            return None
        return round(current.classes[name].map50, 4)

    return {
        "newMap50": round(new.map50, 4),
        "currentMap50": None if current is None else round(current.map50, 4),
        "classes": [{"classCode": name, "instances": counts.get(name, 0),
                     "newMap50": round(new.classes[name].map50, 4) if name in new.classes else 0.0,
                     "currentMap50": current_score(name)} for name in classes],
        "trainImages": train_images,
        "validImages": valid_images,
    }


def version_name(now: datetime) -> str:
    return f"epp_p{now:%Y%m%d_%H%M}"


def trainable_weights(model_path: str) -> Path:
    """The .pt to fine-tune from: a TensorRT/ONNX export is not trainable, its best.pt next to it is."""
    path = Path(model_path)
    if path.suffix == ".pt":
        return path
    for candidate in (path.with_suffix(".pt"), path.parent / "best.pt"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No se encontró el .pt del modelo {path.name} para reentrenarlo")


# ---------- Ultralytics (not unit tested: needs a GPU) ----------

def ultralytics_train(weights: Path, data_yaml: Path, epochs: int, project: Path, name: str, settings,
                      on_progress: Callable[[int, int, int, bool], bool]) -> Path:
    """Fine-tunes `weights`. `on_progress(epoch, batch, batches, epoch_done)` (epoch 1-based) is called after every
    batch and at the end of every epoch; returning False aborts right after the current batch with TrainingCancelled.
    (Setting `trainer.stop` would still run a full validation before stopping: minutes on a GTX 1650 with the
    cameras paused.)"""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    done = {"batch": 0}

    def epoch_start(trainer):
        done["batch"] = 0

    def batch_end(trainer):
        done["batch"] += 1
        if not on_progress(trainer.epoch + 1, done["batch"], len(trainer.train_loader), False):
            raise TrainingCancelled()

    def epoch_end(trainer):
        batches = len(trainer.train_loader)
        if not on_progress(trainer.epoch + 1, batches, batches, True):
            raise TrainingCancelled()

    model.add_callback("on_train_epoch_start", epoch_start)
    model.add_callback("on_train_batch_end", batch_end)
    model.add_callback("on_fit_epoch_end", epoch_end)
    # batch=-1: Ultralytics measures the GPU and uses ~60 % of its memory (4 GB on a GTX 1650, where it also trains
    # without AMP). With a fixed batch that does not fit, it halves it during the first epoch.
    model.train(data=str(data_yaml), epochs=epochs, imgsz=settings.training_imgsz, batch=settings.training_batch,
                workers=settings.training_workers, device=settings.torch_device, patience=max(10, epochs // 3),
                project=str(project), name=name, exist_ok=True, plots=False, verbose=False)
    return project / name / "weights" / "best.pt"


def ultralytics_evaluate(weights: Path, data_yaml: Path, settings) -> Evaluation:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    result = model.val(data=str(data_yaml), split="val", imgsz=settings.training_imgsz, batch=eval_batch(settings.training_batch),
                       device=settings.torch_device, plots=False, verbose=False, workers=0)
    names = model.names
    classes = {names[int(c)]: ClassScore(0, float(ap)) for c, ap in zip(result.box.ap_class_index, result.box.ap50)}
    return Evaluation(float(result.box.map50), classes)


def eval_batch(training_batch: int) -> int:
    """Validation does not keep gradients: the training batch is enough, and 8 when the training batch is automatic."""
    return training_batch if training_batch > 0 else 8


def model_classes(weights: str) -> list[str]:
    from ultralytics import YOLO

    names = YOLO(weights).names
    return [names[k] for k in sorted(names)]


# ---------- progress ----------

def training_fraction(epoch: int, epochs: int, batch: int, batches: int) -> float:
    """Share of the training done (0..1); `epoch` is 1-based and `batch` the batches finished in it."""
    if epochs <= 0 or batches <= 0 or epoch <= 0:
        return 0.0
    return min(1.0, ((epoch - 1) * batches + min(batch, batches)) / (epochs * batches))


def eta_seconds(elapsed: float, fraction: float) -> int | None:
    """Seconds left at the speed so far; None until there is enough to estimate (1 % or 30 s)."""
    if fraction <= 0 or (fraction < 0.01 and elapsed < 30):
        return None
    return max(0, round(elapsed / fraction - elapsed))


# ---------- runner ----------

class TrainingRunner:
    """One training at a time on this node. `trainer`, `evaluator` and `classes_of` are replaced in tests."""

    def __init__(self, service, api, trainer=ultralytics_train, evaluator=ultralytics_evaluate, classes_of=model_classes,
                 clock=datetime.now, monotonic=time.monotonic):
        self.service, self.api = service, api
        self.trainer, self.evaluator, self.classes_of, self.clock, self.monotonic = trainer, evaluator, classes_of, clock, monotonic
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.job_id: str | None = None
        self.stage: str | None = None
        self.epoch = 0
        self.epochs = 0
        self.batch = 0
        self.batches = 0
        self._training_started: float | None = None
        self._cancel = threading.Event()
        self._classes_cache: tuple[str, list[str]] | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, job_id: str) -> bool:
        """False when another job is running."""
        with self._lock:
            if self.running:
                return job_id == self.job_id
            self.job_id, self.stage, self.epoch = job_id, "Preparing", 0
            self.epochs = self.batch = self.batches = 0
            self._training_started = None
            self._cancel.clear()
            self._thread = threading.Thread(target=self._run, args=(job_id,), daemon=True, name=f"training-{job_id[:8]}")
            self._thread.start()
            return True

    def cancel(self, job_id: str) -> bool:
        if self.running and self.job_id == job_id:
            self._cancel.set()
            return True
        return False

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def status(self) -> dict:
        model_path = self.service.settings.model_path
        return {"running": self.running, "jobId": self.job_id if self.running else None, "stage": self.stage if self.running else None,
                "epoch": self.epoch, "modelVersion": self.service.settings.model_version, "modelClasses": self.current_classes(model_path),
                "progress": self.progress() if self.running else None}

    def progress(self) -> dict:
        """Detail of the stage for the progress bar: epoch in course, batches of it, share of the training and time left."""
        training = self.stage == "Training"
        epoch = min(self.epoch + 1, self.epochs) if training and self.batch < self.batches else self.epoch
        fraction = training_fraction(epoch, self.epochs, self.batch, self.batches) if training else (1.0 if self.stage == "Evaluating" else 0.0)
        elapsed = self.monotonic() - self._training_started if self._training_started is not None else 0.0
        return {"stage": self.stage, "epoch": epoch, "epochs": self.epochs, "batch": self.batch if training else 0,
                "batches": self.batches if training else 0, "percent": round(fraction * 100, 1),
                "etaSeconds": eta_seconds(elapsed, fraction) if training else None}

    def current_classes(self, model_path: str) -> list[str]:
        if self._classes_cache is None or self._classes_cache[0] != model_path:
            try:
                self._classes_cache = (model_path, self.classes_of(model_path))
            except Exception:  # noqa: BLE001 - the status must answer even if the weights cannot be read
                log.exception("Could not read the classes of %s", model_path)
                return []
        return self._classes_cache[1]

    # ---- the job ----

    def _report(self, job_id: str, stage: str, epoch: int) -> None:
        self.stage, self.epoch = stage, max(epoch, 0)
        try:
            if self.api.training_progress(job_id, stage, self.epoch):
                self._cancel.set()
        except Exception as ex:  # noqa: BLE001 - a lost report must not stop the training
            log.warning("Could not report the training progress: %s", ex)
        if self._cancel.is_set():
            raise TrainingCancelled()

    def _run(self, job_id: str) -> None:
        settings = self.service.settings
        work = Path(settings.models_dir) / "_jobs" / job_id
        paused = False
        try:
            self._report(job_id, "Preparing", 0)
            work.mkdir(parents=True, exist_ok=True)
            archive = work / "plataforma.zip"
            self.api.download_training_dataset(job_id, archive)
            platform = work / "plataforma"
            with zipfile.ZipFile(archive) as z:
                z.extractall(platform)
            classes = read_names(platform / "data.yaml")
            base = Path(settings.training_base_dataset) if settings.training_base_dataset else None
            dataset = work / "dataset"
            counts = build_dataset(platform, base, classes, dataset)
            if not counts.get("valid"):
                raise ValueError("No hay imágenes de validación: agregue imágenes de más días o configure TRAINING_BASE_DATASET")
            log.info("Training %s: %s images, classes %s", job_id, counts, classes)

            current_weights = trainable_weights(settings.model_path)
            current_classes = self.current_classes(settings.model_path)
            self.service.pause_analysis()
            paused = True

            epochs = read_job(platform)["epochs"]
            self.epochs = epochs
            self._report(job_id, "Training", 0)
            version = version_name(self.clock())

            def on_progress(epoch: int, batch: int, batches: int, epoch_done: bool) -> bool:
                if self._training_started is None:
                    self._training_started = self.monotonic()
                self.batch, self.batches = batch, batches
                if not epoch_done:
                    return not self._cancel.is_set()
                try:
                    self._report(job_id, "Training", epoch)   # the platform stores whole epochs
                except TrainingCancelled:
                    return False
                return True

            new_weights = self.trainer(current_weights, dataset / "data.yaml", epochs, Path(settings.models_dir), version, settings, on_progress)
            if self._cancel.is_set():
                raise TrainingCancelled()

            self._report(job_id, "Evaluating", epochs)
            valid_counts = instances(dataset / "valid" / "labels", classes)
            new = self.evaluator(new_weights, dataset / "data.yaml", settings)
            current = None
            if current_classes:
                current = self.evaluator(current_weights, remapped_valid(dataset, classes, current_classes, work / "actual"), settings)
            metrics = metrics_payload(new, current, valid_counts, classes, counts.get("train", 0), counts.get("valid", 0))
            self.api.training_result(job_id, version, metrics)
            log.info("Training %s finished: %s (mAP50 %.3f)", job_id, version, new.map50)
        except TrainingCancelled:
            log.info("Training %s cancelled", job_id)
        except Exception as ex:  # noqa: BLE001 - reported to the platform
            log.exception("Training %s failed", job_id)
            try:
                self.api.training_failed(job_id, f"{type(ex).__name__}: {ex}")
            except Exception:  # noqa: BLE001
                log.exception("Could not report the failure of training %s", job_id)
        finally:
            if paused:
                self.service.resume_analysis()
            self.stage = None
            shutil.rmtree(work, ignore_errors=True)
