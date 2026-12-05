"""Frames of the production cameras saved as a dataset to label in Roboflow (DATASET_CAPTURE).

The capture reuses the detections the worker already computed: it spends no GPU. For each camera it keeps:
- only frames with persons, whose scene changed since the last saved frame;
- at most one frame every `interval_sec`, or every `hard_interval_sec` for the cases the model finds hard
  (an EPP box of low confidence, an evaluated person without any EPP, a person who appears or disappears);
- the original frame at full resolution: neither the preprocessed nor the face-pixelated one.

Each camera writes to <DATASET_DIR>/captura_nodo_<camera>/ with images/, labels/ (the model's detections as YOLO
suggestions, in the 8 unified classes) and data.yaml, ready to upload to Roboflow. File names carry the camera, day
and time (nodo_camara1_20261128-101530_00012.jpg) so that train/valid/test can be split by day. The merge of
datasets ignores the captura_* folders until they are reviewed.

JPEG encoding and disk writes run in a background thread; when it falls behind, frames are dropped, never the
camera's analysis. A camera stops capturing when its folder reaches `max_mb`.
"""
import logging
import queue
import re
import threading
import time
import unicodedata
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from .rules import PersonObs

log = logging.getLogger(__name__)

# Same order as ml/training/merge_datasets.py: the labels must match the unified dataset.
CLASSES = ["careta_soldar", "guantes", "calzado", "mandil", "traje", "protector_facial", "lentes", "persona"]
PERSON = CLASSES.index("persona")
THUMBNAIL = (160, 90)       # enough to see a distant person move
PIXEL_CHANGE = 25           # gray levels for a pixel to count as changed (not compression noise)
JPEG_QUALITY = 95
FOLDER = re.compile(r"^captura_nodo_[a-z0-9]+$")
DAY = re.compile(r"^\d{8}$")
NAME_DAY = re.compile(r"_(\d{8})-\d{6}_\d{5}$")     # nodo_camara1_20261128-101530_00012
INDEX = re.compile(r"_(\d{5})$")


@dataclass(frozen=True)
class CaptureSettings:
    root: Path
    interval_sec: float = 120.0
    hard_interval_sec: float = 30.0
    hard_conf: float = 0.5
    min_change_pct: float = 0.1
    max_mb: int = 5000


def slug(name: str) -> str:
    """'Camara 1' -> 'camara1': safe for folder and file names."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "", plain) or "camara"


def wanted(camera_id: str, camera_name: str, selection: frozenset[str]) -> bool:
    """DATASET_CAPTURE: '*' captures every analyzed camera; otherwise a list of names or ids."""
    return "*" in selection or bool({camera_id, camera_name} & selection)


def thumbnail(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, THUMBNAIL, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)


def changed(previous: np.ndarray | None, current: np.ndarray, min_change_pct: float) -> bool:
    """A still scene adds no new examples: at least `min_change_pct` % of the pixels must change."""
    if previous is None:
        return True
    return float(np.mean(cv2.absdiff(previous, current) > PIXEL_CHANGE)) * 100 >= min_change_pct


def yolo_line(cls: int, box: tuple[float, float, float, float]) -> str:
    """Normalized box (x, y, w, h from the corner) -> YOLO line (center), clipped to the frame."""
    x, y, w, h = box
    x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(1.0, x + w), min(1.0, y + h)
    return f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def label_lines(persons: list[PersonObs], epp_boxes: list[tuple[str, tuple, float]]) -> list[str]:
    """The model's detections as YOLO suggestions; EPP classes outside the unified dataset are left out."""
    lines = [yolo_line(PERSON, p.box) for p in persons]
    lines += [yolo_line(CLASSES.index(label), box) for label, box, _ in epp_boxes if label in CLASSES and label != "persona"]
    return lines


def is_hard(persons: list[PersonObs], epp_boxes: list[tuple[str, tuple, float]], previous_ids: set[int], hard_conf: float) -> bool:
    """Frames where the model is unsure: the ones that teach it most once corrected."""
    if any(conf < hard_conf for _, _, conf in epp_boxes):
        return True
    if any(p.epp_evaluated and not p.epp for p in persons):
        return True
    return {p.track_id for p in persons} != previous_ids


class DatasetCapture:
    """One per camera. `offer` is called by the worker after each analyzed frame and returns at once."""

    def __init__(self, camera_name: str, settings: CaptureSettings):
        self.settings = settings
        self.prefix = f"nodo_{slug(camera_name)}"
        self.folder = settings.root / f"captura_{self.prefix}"
        self.saved = 0
        self.full = False
        self._last_saved_at = 0.0
        self._last_thumb: np.ndarray | None = None
        self._previous_ids: set[int] = set()
        self._queue: queue.Queue = queue.Queue(maxsize=4)
        self._prepare()
        self._thread = threading.Thread(target=self._write_loop, daemon=True, name=f"dataset-{self.prefix}")
        self._thread.start()

    def _prepare(self) -> None:
        (self.folder / "images").mkdir(parents=True, exist_ok=True)
        (self.folder / "labels").mkdir(exist_ok=True)
        data = self.folder / "data.yaml"
        if not data.exists():
            data.write_text(yaml.safe_dump({"path": ".", "train": "images", "val": "images", "nc": len(CLASSES),
                                            "names": CLASSES}, allow_unicode=True), encoding="utf-8")
        # Continue the numbering, also after downloaded days were deleted: earlier captures are never overwritten.
        indexes = [int(m.group(1)) for f in (self.folder / "images").glob("*.jpg") if (m := INDEX.search(f.stem))]
        self._index = max(indexes, default=-1) + 1
        self.recount()

    def recount(self) -> None:
        """Size of the folder from disk (after a day was deleted the capture resumes if it was full)."""
        self._bytes = folder_bytes(self.folder)
        self.full = self._bytes >= self.settings.max_mb * 1024 * 1024

    def offer(self, frame: np.ndarray, ts: float, persons: list[PersonObs], epp_boxes: list[tuple[str, tuple, float]]) -> bool:
        """Queues the frame if it is worth labeling; True when queued."""
        previous_ids, self._previous_ids = self._previous_ids, {p.track_id for p in persons}
        if self.full or not persons:
            return False
        hard = is_hard(persons, epp_boxes, previous_ids, self.settings.hard_conf)
        wait = self.settings.hard_interval_sec if hard else self.settings.interval_sec
        if ts - self._last_saved_at < wait:
            return False
        thumb = thumbnail(frame)
        if not changed(self._last_thumb, thumb, self.settings.min_change_pct):
            return False
        try:
            # A copy: the reader may reuse its buffer for the next frame.
            self._queue.put_nowait((frame.copy(), ts, label_lines(persons, epp_boxes)))
        except queue.Full:
            return False
        self._last_saved_at, self._last_thumb = ts, thumb
        return True

    def close(self) -> None:
        self._queue.put(None)

    def _write_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._write(*item)
            except Exception:  # noqa: BLE001 - a disk error must not stop the camera
                log.exception("[%s] could not save a dataset frame", self.prefix)
            finally:
                self._queue.task_done()

    def _write(self, frame: np.ndarray, ts: float, lines: list[str]) -> None:
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            return
        if self._bytes + len(jpeg) > self.settings.max_mb * 1024 * 1024:
            self.full = True
            log.warning("[%s] dataset folder reached %d MB: capture stopped. Upload it to Roboflow and empty it.",
                        self.prefix, self.settings.max_mb)
            return
        name = f"{self.prefix}_{datetime.fromtimestamp(ts):%Y%m%d-%H%M%S}_{self._index:05d}"
        (self.folder / "images" / f"{name}.jpg").write_bytes(jpeg.tobytes())
        label = "".join(f"{line}\n" for line in lines)
        (self.folder / "labels" / f"{name}.txt").write_text(label, encoding="utf-8")
        self._index += 1
        self._bytes += len(jpeg) + len(label)
        self.saved += 1
        if self.saved == 1 or self.saved % 100 == 0:
            log.info("[%s] %d dataset frames saved in %s", self.prefix, self.saved, self.folder)


def create_capture(camera_id: str, camera_name: str, settings, enabled: bool = False) -> DatasetCapture | None:
    """The camera's capture when the platform turns it on for the camera (`enabled`) or DATASET_CAPTURE selects it, else None."""
    if not enabled and not wanted(camera_id, camera_name, settings.dataset_capture):
        return None
    return DatasetCapture(camera_name, CaptureSettings(Path(settings.dataset_dir), settings.dataset_interval_sec,
                                                      settings.dataset_hard_interval_sec, settings.dataset_hard_conf,
                                                      settings.dataset_min_change_pct, settings.dataset_max_mb))


def wait_written(capture: DatasetCapture, timeout: float = 5.0) -> None:
    """Tests: waits until the writer thread has emptied its queue."""
    end = time.time() + timeout
    while capture._queue.unfinished_tasks and time.time() < end:
        time.sleep(0.01)


# ---- Download from the platform: the captured days of each camera ----

def folder_bytes(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def _day_of(path: Path) -> str | None:
    match = NAME_DAY.search(path.stem)
    return match.group(1) if match else None


def list_days(root: Path) -> list[dict]:
    """Captured days of every camera folder, newest first: folder, camera, day (YYYYMMDD), frames and bytes."""
    days = []
    for folder in sorted(p for p in Path(root).glob("captura_nodo_*") if p.is_dir() and FOLDER.match(p.name)):
        per_day: dict[str, list[int]] = {}
        for image in (folder / "images").glob("*.jpg"):
            day = _day_of(image)
            if day:
                label = folder / "labels" / f"{image.stem}.txt"
                size = image.stat().st_size + (label.stat().st_size if label.exists() else 0)
                totals = per_day.setdefault(day, [0, 0])
                totals[0] += 1
                totals[1] += size
        for day, (frames, size) in per_day.items():
            days.append({"folder": folder.name, "camera": folder.name.removeprefix("captura_nodo_"), "day": day,
                         "frames": frames, "bytes": size})
    return sorted(days, key=lambda d: (d["day"], d["folder"]), reverse=True)


def day_folder(root: Path, folder: str, day: str) -> Path | None:
    """The camera folder when `folder` and `day` are valid names (never a path chosen by the caller)."""
    if not FOLDER.match(folder) or not DAY.match(day):
        return None
    path = Path(root) / folder
    return path if path.is_dir() else None


def day_images(folder: Path, day: str) -> list[Path]:
    return sorted(f for f in (folder / "images").glob("*.jpg") if _day_of(f) == day)


def write_day_zip(folder: Path, day: str, target) -> int:
    """ZIP ready for Roboflow (images/, labels/, data.yaml) of one day; returns the number of frames.

    The JPEGs are stored without compression: they are already compressed.
    """
    images = day_images(folder, day)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
        data = folder / "data.yaml"
        if data.exists():
            archive.write(data, "data.yaml")
        for image in images:
            archive.write(image, f"images/{image.name}")
            label = folder / "labels" / f"{image.stem}.txt"
            if label.exists():
                archive.write(label, f"labels/{label.name}")
    return len(images)


def delete_day(folder: Path, day: str) -> int:
    """Deletes the frames and labels of one day (after downloading them); returns how many frames."""
    images = day_images(folder, day)
    for image in images:
        image.unlink(missing_ok=True)
        (folder / "labels" / f"{image.stem}.txt").unlink(missing_ok=True)
    return len(images)
