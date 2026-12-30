import io
from pathlib import Path

import pytest
from PIL import Image

from app import create_app
from plant_disease.inference import read_leaf
from plant_disease.settings import MAX_UPLOAD

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    return create_app({"TESTING": True}).test_client()


def test_home_and_readiness(client):
    assert b"LeafScope" in client.get("/").data
    assert client.get("/healthz").get_json() == {"status": "ok", "classes": 38}


@pytest.mark.parametrize("crop, condition", [("apple", "Healthy"), ("corn", "Common rust"), ("tomato", "Late blight")])
def test_held_out_samples(client, crop, condition):
    sample = ROOT / "static" / "samples" / f"{crop}.jpg"
    with sample.open("rb") as file:
        response = client.post("/api/predict", data={"image": (file, "leaf.jpg")})
    assert response.status_code == 200
    prediction = response.get_json()
    assert prediction["crop"].lower() == crop
    assert prediction["condition"] == condition
    assert 0 <= prediction["confidence"] <= 1
    assert len(prediction["alternatives"]) == 2
    assert prediction["latency_ms"] > 0
    assert prediction["heatmap"].startswith("data:image/jpeg;base64,")
    assert prediction["heatmap"] != prediction["original"]
    assert prediction["recommendation"]


def test_upload_errors(client):
    path = "/api/predict"
    assert client.post(path).status_code == 400
    assert client.post(path, data={"image": (io.BytesIO(b"invalid"), "leaf.jpg")}).status_code == 400
    assert client.post(path, data={"image": (io.BytesIO(b"0" * (MAX_UPLOAD + 65536)), "large.jpg")}).status_code == 413


@pytest.mark.parametrize("format", ["PNG", "WEBP"])
def test_other_supported_formats(client, format):
    stream = io.BytesIO()
    with Image.open(ROOT / "static" / "samples" / "apple.jpg") as source:
        source.convert("RGB").save(stream, format=format)
    stream.seek(0)
    response = client.post("/api/predict", data={"image": (stream, f"apple.{format.lower()}")})
    assert response.status_code == 200
    assert response.get_json()["crop"] == "Apple"


def test_unsupported_format_and_exif_orientation():
    source = io.BytesIO()
    im = Image.new("RGB", (8, 12))
    im.save(source, format="GIF")
    source.seek(0)
    with pytest.raises(ValueError, match="JPG, PNG, or WebP"):
        read_leaf(source)
    source = io.BytesIO()
    exif = im.getexif()
    exif[274] = 6
    im.save(source, format="JPEG", exif=exif)
    source.seek(0)
    assert read_leaf(source).size == (12, 8)


def test_unavailable_model(tmp_path):
    client = create_app({"TESTING": True, "MODEL_PATH": tmp_path / "missing.onnx"}).test_client()
    assert client.get("/healthz").status_code == 503
    assert client.post("/api/predict").status_code == 503
