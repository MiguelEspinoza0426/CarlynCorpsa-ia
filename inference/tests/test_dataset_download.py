import io
import zipfile

from fastapi.testclient import TestClient

from carlyn_inference import dataset_capture
from carlyn_inference.server import create_app
from carlyn_inference.service import InferenceService
from carlyn_inference.settings import Settings
from tests.test_service import FakeApi, FakeWorker

KEY = {"X-Internal-Key": "secret"}


def make_folder(root, camera="camara1", names=("20261128-101530_00000", "20261128-111530_00001", "20261129-081530_00002")):
    folder = root / f"captura_nodo_{camera}"
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir()
    (folder / "data.yaml").write_text("names: [persona]\n", encoding="utf-8")
    for name in names:
        (folder / "images" / f"nodo_{camera}_{name}.jpg").write_bytes(b"\xff\xd8" + name.encode())
        (folder / "labels" / f"nodo_{camera}_{name}.txt").write_text("7 0.5 0.5 0.1 0.3\n", encoding="utf-8")
    return folder


def client(tmp_path):
    service = InferenceService(Settings(ingest_api_key="node-key", dataset_dir=str(tmp_path)), api=FakeApi().client(),
                               worker_factory=FakeWorker)
    service.refresh_config()
    return service, TestClient(create_app(service, internal_key="secret"))


def test_lists_days_newest_first(tmp_path):
    make_folder(tmp_path)
    days = dataset_capture.list_days(tmp_path)
    assert [(d["day"], d["frames"]) for d in days] == [("20261129", 1), ("20261128", 2)]
    assert days[0]["folder"] == "captura_nodo_camara1" and days[0]["camera"] == "camara1" and days[0]["bytes"] > 0


def test_zip_of_one_day_is_ready_for_roboflow(tmp_path):
    make_folder(tmp_path)
    _, http = client(tmp_path)
    response = http.get("/dataset/captura_nodo_camara1/20261128.zip", headers=KEY)
    assert response.status_code == 200 and response.headers["content-type"] == "application/zip"
    names = sorted(zipfile.ZipFile(io.BytesIO(response.content)).namelist())
    assert names == ["data.yaml",
                     "images/nodo_camara1_20261128-101530_00000.jpg", "images/nodo_camara1_20261128-111530_00001.jpg",
                     "labels/nodo_camara1_20261128-101530_00000.txt", "labels/nodo_camara1_20261128-111530_00001.txt"]
    assert not list(tmp_path.glob("*.zip"))


def test_endpoints_require_the_key_and_valid_names(tmp_path):
    make_folder(tmp_path)
    (tmp_path / "secreto.txt").write_text("x")
    _, http = client(tmp_path)
    assert http.get("/dataset/days").status_code == 401
    days = http.get("/dataset/days", headers=KEY).json()
    assert [d["day"] for d in days["days"]] == ["20261129", "20261128"]
    assert days["days"][0]["cameraId"] is None            # FakeWorker has no capture
    assert http.get("/dataset/captura_nodo_camara1/20261127.zip", headers=KEY).status_code == 404
    assert http.get("/dataset/..%2Fsecreto/20261128.zip", headers=KEY).status_code == 404
    assert http.get("/dataset/captura_nodo_camara1/2026112.zip", headers=KEY).status_code == 404
    assert http.delete("/dataset/otra_carpeta/20261128", headers=KEY).status_code == 404


def test_delete_a_downloaded_day_resumes_a_full_capture(tmp_path):
    folder = make_folder(tmp_path)
    service, http = client(tmp_path)
    capture = dataset_capture.DatasetCapture("Camara 1", dataset_capture.CaptureSettings(tmp_path, max_mb=0))
    assert capture.full
    worker = service.workers["cam-1"]
    worker.dataset = capture

    days = http.get("/dataset/days", headers=KEY).json()
    assert days["capturing"] == [worker.camera.name] and days["days"][0]["cameraId"] == "cam-1"

    capture.settings = dataset_capture.CaptureSettings(tmp_path, max_mb=1)
    assert http.delete("/dataset/captura_nodo_camara1/20261128", headers=KEY).json() == {"deleted": 2}
    assert not capture.full
    assert sorted(f.name for f in (folder / "images").iterdir()) == ["nodo_camara1_20261129-081530_00002.jpg"]
    assert len(list((folder / "labels").iterdir())) == 1
    capture.close()


def test_numbering_continues_after_deleting_days(tmp_path):
    make_folder(tmp_path, names=("20261128-101530_00007",))
    capture = dataset_capture.DatasetCapture("Camara 1", dataset_capture.CaptureSettings(tmp_path))
    assert capture._index == 8
    capture.close()
