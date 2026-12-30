# LeafScope

LeafScope classifies leaf photos into 38 crop and condition categories from PlantVillage. The Flask app takes a JPG, PNG, or WebP upload and returns a predicted condition, a confidence score, a Grad-CAM overlay, and a suggested next step.

## Run locally

Use Python 3.12. The included ONNX model runs on a CPU and the app needs no dataset download.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open [localhost:8000](http://localhost:8000). Select a sample for an immediate analysis, or choose a photo and select **Analyze leaf**. Toggle the Grad-CAM overlay to compare it with the original image.

```bash
curl -fsS http://localhost:8000/healthz
curl -fsS -F image=@static/samples/tomato.jpg http://localhost:8000/api/predict
```

The API takes one multipart field named `image`. It accepts files up to 8 MB and images up to 16 megapixels. The server releases the upload after processing. The response includes JPEG data URLs for the preview and heatmap, the top match and two alternatives, and server-side processing time in milliseconds. A low score prompts a retake. A high score can still be wrong on field photos or unsupported crops.

## Reproduce training and evaluation

Install the training requirements and PyTorch. Choose the CPU wheel index for CPU training or a compatible CUDA wheel index for GPU training. The runs in the report used CUDA 12.6.

```bash
python -m pip install -r requirements-training.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126

python -m plant_disease.prepare_data
python -m plant_disease.preprocess --additional-data data/PlantVillage

python -m plant_disease.train --architecture baseline --image-size 96 --batch-size 192 --epochs 8 --output artifacts/baseline.pt
python -m plant_disease.train --architecture efficientnet_b0 --image-size 160 --batch-size 128 --head-epochs 1 --epochs 4 --output artifacts/efficientnet_b0.pt
python -m plant_disease.evaluate artifacts/baseline.pt --out artifacts/evaluation/baseline
python -m plant_disease.evaluate artifacts/efficientnet_b0.pt --out artifacts/evaluation/efficientnet
python -m plant_disease.export artifacts/efficientnet_b0.pt
python -m plant_disease.visualize static/samples/apple.jpg static/samples/corn.jpg static/samples/tomato.jpg
```

The download is about 2.04 GiB. The helper extracts the RGB images and downloads the published train/test manifests and leaf grouping map. If Kaggle asks you to sign in, download the ZIP from the dataset page and pass it via `python -m plant_disease.prepare_data --archive /path/to/archive.zip`. The transfer stage downloads ImageNet weights on its first run. Use `--workers 0` when shared memory is limited. Use `--batch-size` to adjust memory usage.

The optional `--additional-data` argument uses the supplied archive at `data/PlantVillage`. It maps its folder names to the existing labels, checks each image by SHA-256, and uses one local copy of each match in its original partition. Duplicate directories and images outside the established split are excluded from the replacement. Omit the argument if you only have the primary archive. Evaluation reports include a subset score and a source path for predictions made on files from the supplied archive. [Supplied Kaggle dataset](https://www.kaggle.com/datasets/emmarex/plantdisease)

See the [project report](REPORT.md) for the exact run, held-out metrics, plots, and milestone dates. The [Kaggle PlantVillage archive](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset), [published split files](https://huggingface.co/datasets/mohanty/PlantVillage), and [original study](https://doi.org/10.3389/fpls.2016.01419) provide the source data and context. The sample leaves come from the published test split.

## Test

```bash
python -m pip install pytest==9.0.2
python -m pytest -q
```

The tests use the exported model and bundled held-out samples. The Flask app supports JPEG, PNG, and WebP and validates each upload by decoding it. `/healthz` reports availability of the model.

For browser testing, keep the server running in another terminal.

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/check_browser.py
```

## Docker and Render

```bash
docker build -t leafscope .
docker run --rm --memory=512m --memory-swap=512m -p 127.0.0.1:8000:8000 leafscope
```

The Docker image packages the model and serves Flask with one Gunicorn worker. It uses `PORT` (8000 by default). To publish it, push the project to a GitHub or GitLab repository you want to connect to Render, then choose **New → Blueprint** in Render and select that repository. The included `render.yaml` selects the **Free** Docker plan and configures `/healthz`. Render assigns an `onrender.com` URL once the service is healthy. Git ignores the local environment and dataset archives.

Render’s free service sleeps after 15 idle minutes and shares 750 free instance hours per workspace per calendar month. For a demo with a firm $0 budget, keep the service on the Free plan and leave the workspace without a payment method. Render documents that excess bandwidth then causes suspension and excess build usage pauses new builds until the next month. [Render free-tier documentation](https://render.com/docs/free)
