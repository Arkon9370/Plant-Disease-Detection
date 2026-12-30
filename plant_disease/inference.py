import base64
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

from .settings import MAX_PIXELS, MAX_UPLOAD, MEAN, STD

CROP_NAMES = {
    "Cherry_(including_sour)": "Cherry",
    "Corn_(maize)": "Corn",
    "Pepper,_bell": "Bell pepper",
}
CONDITION_NAMES = {
    "Haunglongbing_(Citrus_greening)": "Citrus greening",
    "Cercospora_leaf_spot Gray_leaf_spot": "Gray leaf spot",
    "Leaf_blight_(Isariopsis_Leaf_Spot)": "Leaf blight (Isariopsis leaf spot)",
    "Spider_mites Two-spotted_spider_mite": "Two-spotted spider mite",
    "Tomato_Yellow_Leaf_Curl_Virus": "Yellow leaf curl virus",
    "Tomato_mosaic_virus": "Mosaic virus",
    "Esca_(Black_Measles)": "Esca (Black measles)",
}
EXTENSION_URL = "https://extension.umn.edu/garden-and-home/yard-and-garden/yard-and-garden-problems/managing-plant-diseases-in-the-home-garden"


def label_parts(key):
    crop, condition = key.split("___", 1)
    return (CROP_NAMES.get(crop, crop.replace("_", " ")),
            CONDITION_NAMES.get(condition, condition.replace("_", " ").strip().capitalize()))


def next_step(key, confidence):
    if confidence < 0.60:
        return ("Take a fresh photo in indirect daylight with one leaf in focus. Compare the "
                "symptoms on several leaves and ask your local extension office if they persist.")
    if key.endswith("___healthy"):
        return "Keep monitoring new growth and the undersides of leaves for changes."
    condition = key.lower()
    if "late_blight" in condition:
        return ("Photograph the whole plant and contact your local extension office promptly for "
                "confirmation. Avoid moving potentially affected plants or wet foliage.")
    if "early_blight" in condition:
        return ("Check lower leaves for concentric rings. Water at soil level and use mulch "
                "to reduce soil splash. Confirm the condition before treating.")
    if "powdery_mildew" in condition:
        return ("Check nearby leaves for a white, powdery coating. Improve airflow around the "
                "plant and ask your local extension office to confirm the condition.")
    if "virus" in condition or "greening" in condition:
        return ("Ask your local extension office to confirm the condition. Avoid taking cuttings "
                "from the affected plant and check nearby plants for similar symptoms.")
    if "spider_mite" in condition:
        return ("Inspect leaf undersides for fine webbing and mites. Separate affected potted "
                "plants and ask your local extension office about control options.")
    if "esca" in condition:
        return ("Photograph symptoms across the vine and ask a local viticulture adviser "
                "to confirm the cause before pruning or treating it.")
    return ("Check neighboring leaves for similar symptoms and water at soil level to limit "
            "leaf wetness. Ask your local extension office to confirm the condition before treating.")


def read_leaf(stream):
    raw = stream.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise ValueError("Choose an image under 8 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Choose a JPG, PNG, or WebP photo.")
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Choose a photo up to 16 megapixels.")
            if getattr(source, "is_animated", False):
                raise ValueError("Choose a single photo instead of an animated image.")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("This image could not be opened. Choose a readable JPG, PNG, or WebP.") from error


def image_tensor(image, size):
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / np.float32(255)
    normalized = (pixels - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...])


def overlay_cam(image, cam):
    preview = image.copy()
    preview.thumbnail((640, 640), Image.Resampling.LANCZOS)
    if cam.max() <= 0:
        return preview, None
    strength = Image.fromarray(cam / cam.max()).resize(preview.size, Image.Resampling.BILINEAR)
    strength = np.clip(np.asarray(strength), 0, 1)
    ramp = np.array([(36, 71, 122), (40, 179, 166), (245, 225, 77), (245, 117, 48), (214, 47, 36)])
    levels = np.linspace(0, 1, len(ramp))
    color = np.stack([np.interp(strength, levels, ramp[:, channel]) for channel in range(3)], axis=-1)
    alpha = (0.64 * strength)[..., None]
    mixed = np.asarray(preview) * (1 - alpha) + color * alpha
    return preview, Image.fromarray(mixed.astype(np.uint8))


def image_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=87)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class Predictor:
    def __init__(self, path, threads=2):
        path = Path(path)
        metadata = json.loads(path.with_suffix(".json").read_text())
        self.classes = metadata["classes"]
        self.size = metadata["image_size"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    def predict(self, image):
        started = perf_counter()
        logits, cam = self.session.run(None, {"image": image_tensor(image, self.size)})
        exp = np.exp(logits[0] - logits.max())
        probabilities = exp / exp.sum()
        ranked = probabilities.argsort()[::-1][:3]
        top = int(ranked[0])
        crop, condition = label_parts(self.classes[top])
        confidence = float(probabilities[top])
        original, overlay = overlay_cam(image, cam[0])
        return {
            "crop": crop, "condition": condition, "confidence": confidence,
            "status": "uncertain" if confidence < 0.60 else ("healthy" if condition == "Healthy" else "flagged"),
            "recommendation": next_step(self.classes[top], confidence),
            "alternatives": [
                {"crop": label_parts(self.classes[index])[0], "condition": label_parts(self.classes[index])[1],
                 "confidence": float(probabilities[index])}
                for index in ranked[1:]
            ],
            "original": image_url(original), "heatmap": image_url(overlay) if overlay else None,
            "latency_ms": round((perf_counter() - started) * 1000, 1),
        }
