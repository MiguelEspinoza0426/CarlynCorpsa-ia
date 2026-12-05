import numpy as np
import yaml

from carlyn_inference.dataset_capture import (CLASSES, CaptureSettings, DatasetCapture, create_capture, is_hard,
                                              label_lines, slug, wait_written, wanted)
from carlyn_inference.rules import PersonObs
from carlyn_inference.settings import Settings

T0 = 1_795_000_000.0    # a fixed epoch: file names depend on it


def person(track_id=1, epp=frozenset({"careta_soldar"}), evaluated=True, box=(0.1, 0.2, 0.2, 0.6)):
    return PersonObs(track_id, box, 0.9, epp, False, evaluated)


NOISE = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)   # heavy JPEG: > 1 MB


def frame(position=0):
    """The same scene with a dark worker-sized block at `position`: frames with different positions changed."""
    image = NOISE.copy()
    x = 100 + position * 250
    image[200:500, x:x + 120] = 0
    return image


def capture(tmp_path, **kw):
    return DatasetCapture("Cámara 1", CaptureSettings(tmp_path, **{"interval_sec": 60, "hard_interval_sec": 10, **kw}))


def test_slug_and_selection():
    assert slug("Cámara 1") == "camara1"
    assert slug("***") == "camara"
    assert wanted("id-1", "Camara 1", frozenset({"*"}))
    assert wanted("id-1", "Camara 1", frozenset({"Camara 1"}))
    assert wanted("id-1", "Camara 1", frozenset({"id-1"}))
    assert not wanted("id-1", "Camara 1", frozenset({"CAM 3"}))
    assert not wanted("id-1", "Camara 1", frozenset())


def test_disabled_by_default(tmp_path):
    assert create_capture("id-1", "Camara 1", Settings(dataset_dir=str(tmp_path))) is None
    assert not any(tmp_path.iterdir())


def test_the_platform_turns_it_on_per_camera(tmp_path):
    capture = create_capture("id-1", "Camara 1", Settings(dataset_dir=str(tmp_path)), enabled=True)
    assert capture is not None
    capture.close()


def test_labels_use_unified_classes():
    lines = label_lines([person()], [("guantes", (0.1, 0.7, 0.05, 0.05), 0.8), ("casco", (0, 0, 0.1, 0.1), 0.9)])
    assert lines[0].split()[0] == str(CLASSES.index("persona"))
    assert lines[1].split()[0] == str(CLASSES.index("guantes"))
    assert len(lines) == 2   # classes outside the unified dataset are dropped
    x, y, w, h = map(float, lines[0].split()[1:])
    assert (round(x, 3), round(y, 3), round(w, 3), round(h, 3)) == (0.2, 0.5, 0.2, 0.6)


def test_hard_cases():
    sure = [("careta_soldar", (0, 0, 0.1, 0.1), 0.9)]
    assert not is_hard([person()], sure, {1}, 0.5)
    assert is_hard([person()], [("careta_soldar", (0, 0, 0.1, 0.1), 0.3)], {1}, 0.5)   # low confidence
    assert is_hard([person(epp=frozenset())], [], {1}, 0.5)                             # evaluated, no EPP
    assert not is_hard([person(epp=frozenset(), evaluated=False)], [], {1}, 0.5)        # too small to judge
    assert is_hard([person()], sure, {1, 2}, 0.5)                                       # someone disappeared


def test_saves_roboflow_folder(tmp_path):
    c = capture(tmp_path)
    assert c.offer(frame(), T0, [person()], [("careta_soldar", (0.12, 0.2, 0.1, 0.1), 0.9)])
    wait_written(c)
    folder = tmp_path / "captura_nodo_camara1"
    images, labels = list((folder / "images").glob("*.jpg")), list((folder / "labels").glob("*.txt"))
    assert len(images) == 1 and len(labels) == 1 and images[0].stem == labels[0].stem
    assert images[0].stem.startswith("nodo_camara1_") and images[0].stem.endswith("_00000")
    assert len(labels[0].read_text().splitlines()) == 2
    assert yaml.safe_load((folder / "data.yaml").read_text(encoding="utf-8"))["names"] == CLASSES
    c.close()


def test_skips_empty_still_and_too_frequent_frames(tmp_path):
    c = capture(tmp_path)
    assert not c.offer(frame(), T0, [], [])                                  # nobody in the frame
    sure = [("careta_soldar", (0.12, 0.2, 0.1, 0.1), 0.9)]
    c.offer(frame(), T0, [person()], sure)                                   # first: new track ids -> hard
    assert c.offer(frame(1), T0 + 1, [person()], sure) is False              # 1 s later, not hard: waits 60 s
    assert c.offer(frame(), T0 + 61, [person()], sure) is False              # same image: still scene
    assert c.offer(frame(2), T0 + 122, [person()], sure)
    c.close()


def test_hard_frames_wait_less(tmp_path):
    c = capture(tmp_path)
    assert c.offer(frame(), T0, [person()], [])
    assert not c.offer(frame(1), T0 + 5, [person(epp=frozenset())], [])
    assert c.offer(frame(2), T0 + 11, [person(epp=frozenset())], [])
    c.close()


def test_continues_numbering_and_stops_when_full(tmp_path):
    c = capture(tmp_path)
    c.offer(frame(), T0, [person()], [])
    wait_written(c)
    c.close()
    again = capture(tmp_path, max_mb=1)
    again.offer(frame(1), T0 + 100, [person(2)], [])
    wait_written(again)
    names = sorted(f.stem[-5:] for f in (tmp_path / "captura_nodo_camara1" / "images").glob("*.jpg"))
    assert names == ["00000"]            # a 1280x720 noise JPEG is over 1 MB: the second one is not written
    assert again.full
    assert not again.offer(frame(2), T0 + 500, [person(3)], [])
    again.close()


def test_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DATASET_CAPTURE", "Camara 1, CAM 3")
    monkeypatch.setenv("DATASET_DIR", str(tmp_path))
    monkeypatch.setenv("DATASET_INTERVAL_SEC", "30")
    s = Settings.from_env()
    assert s.dataset_capture == frozenset({"Camara 1", "CAM 3"})
    assert s.dataset_interval_sec == 30
    c = create_capture("x", "CAM 3", s)
    assert c is not None and (tmp_path / "captura_nodo_cam3" / "images").is_dir()
    c.close()
