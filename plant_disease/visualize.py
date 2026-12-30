import argparse
import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

from .inference import Predictor, read_leaf


def decoded(data_url):
    return Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1])))


def main():
    parser = argparse.ArgumentParser(description="Plot leaf photos and their Grad-CAM overlays.")
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, default=Path("artifacts/classifier.onnx"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/gradcam_examples.png"))
    args = parser.parse_args()
    predictor = Predictor(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, len(args.images), squeeze=False, layout="constrained",
                             figsize=(3.6 * len(args.images), 6.7))
    for column, path in enumerate(args.images):
        with path.open("rb") as stream:
            predicted = predictor.predict(read_leaf(stream))
        main = f"{predicted['crop']} · {predicted['condition']}"
        axes[0, column].set_title(main + "\nOriginal photo", fontsize=10)
        axes[0, column].imshow(decoded(predicted["original"]))
        if predicted["heatmap"]:
            axes[1, column].imshow(decoded(predicted["heatmap"]))
        else:
            axes[1, column].text(0.5, 0.5, "No positive activation", ha="center")
        axes[1, column].set_title(f"Grad-CAM · {predicted['confidence']:.1%} confidence", fontsize=10)
    for axis in axes.ravel():
        axis.axis("off")
    fig.savefig(args.out, dpi=145, facecolor="#f7f8f2")
    plt.close(fig)


if __name__ == "__main__":
    main()
