import os
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, render_template, request, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from plant_disease.inference import EXTENSION_URL, Predictor, read_leaf
from plant_disease.settings import MAX_UPLOAD

ROOT = Path(__file__).resolve().parent
SAMPLES = {
    "tomato": ("Tomato", "static/samples/tomato.jpg"),
    "corn": ("Corn", "static/samples/corn.jpg"),
    "apple": ("Apple", "static/samples/apple.jpg"),
}


def create_app(config=None):
    app = Flask(__name__)
    app.config.from_mapping(
        MODEL_PATH=os.environ.get("MODEL_PATH", ROOT / "artifacts/classifier.onnx"),
        MODEL_THREADS=int(os.environ.get("MODEL_THREADS", "2")),
        MAX_CONTENT_LENGTH=MAX_UPLOAD + 64 * 1024,
        MAX_FORM_PARTS=8,
    )
    app.config.update(config or {})
    try:
        predictor = Predictor(app.config["MODEL_PATH"], app.config["MODEL_THREADS"])
    except FileNotFoundError:
        app.logger.warning("Model artifact missing at %s", app.config["MODEL_PATH"])
        predictor = None
    inference_lock = Lock()

    @app.get("/")
    def index():
        samples = [
            {"key": key, "name": name, "url": url_for("static", filename=path.removeprefix("static/"))}
            for key, (name, path) in SAMPLES.items() if (ROOT / path).is_file()
        ]
        return render_template("index.html", samples=samples, extension_url=EXTENSION_URL)

    @app.get("/healthz")
    def health():
        if predictor is None:
            return jsonify(status="model unavailable"), 503
        return jsonify(status="ok", classes=len(predictor.classes))

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(error="Choose an image under 8 MB."), 413

    @app.post("/api/predict")
    def predict():
        if predictor is None:
            return jsonify(error="The model is unavailable. Please try again later."), 503
        upload = request.files.get("image")
        if not upload:
            return jsonify(error="Choose a leaf photo first."), 400
        try:
            with inference_lock:
                image = read_leaf(upload.stream)
                result = predictor.predict(image)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        return jsonify(result)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
