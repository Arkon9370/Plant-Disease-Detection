import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from .inference import label_parts
from .model import load_model
from .preprocess import LeafDataset
from .train import loader_for


def plot_confusion(matrix, classes, path):
    names = [" / ".join(label_parts(key)) for key in classes]
    normalized = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(15, 13), layout="constrained")
    image = ax.imshow(normalized, cmap="Greens", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(classes)), labels=names, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(classes)), labels=names, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("PlantVillage held-out test set · row-normalized confusion matrix")
    fig.colorbar(image, ax=ax, label="Share of actual class", fraction=0.035, pad=0.025)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a model on the fixed held-out test split.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/color"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model, checkpoint = load_model(args.checkpoint, device)
    model.to(memory_format=torch.channels_last)
    manifest = json.loads(args.manifest.read_text())
    dataset = LeafDataset(args.data, manifest, "test", checkpoint["image_size"])
    if dataset.classes != checkpoint["classes"]:
        raise ValueError("Manifest label ordering differs from the checkpoint.")
    cuda = device.type == "cuda"
    loader = loader_for(dataset, args.batch_size, args.workers, cuda=cuda)
    predicted, actual, confidence = [], [], []
    start = perf_counter()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
            probabilities = model(images).softmax(1)
            scores, predictions = probabilities.max(1)
            confidence.extend(scores.cpu().tolist())
            predicted.extend(predictions.cpu().tolist())
            actual.extend(labels.tolist())
    elapsed = perf_counter() - start
    classes = dataset.classes
    indices = list(range(len(classes)))
    report = classification_report(actual, predicted, labels=indices, target_names=classes,
                                   zero_division=0, output_dict=True)
    metrics = {"architecture": checkpoint["architecture"], "image_size": checkpoint["image_size"],
               "checkpoint_epoch": checkpoint.get("epoch"), "test_images": len(actual),
               "accuracy": report["accuracy"], "macro": report["macro avg"], "weighted": report["weighted avg"],
               "batch_evaluation_seconds": round(elapsed, 2), "device": str(device)}
    additional_pairs = [
        (target, prediction)
        for (path, _), target, prediction in zip(dataset.samples, actual, predicted)
        if path in dataset.source_overrides
    ]
    if additional_pairs:
        subset_actual, subset_predictions = zip(*additional_pairs)
        subset_labels = sorted(set(subset_actual))
        subset_report = classification_report(subset_actual, subset_predictions, labels=subset_labels,
                                              zero_division=0, output_dict=True)
        metrics["additional_source"] = {
            "test_images": len(additional_pairs),
            "classes": len(subset_labels),
            "accuracy": sum(target == prediction for target, prediction in additional_pairs) / len(additional_pairs),
            "macro": subset_report["macro avg"],
        }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (args.out / "classification_report.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["label", "precision", "recall", "f1-score", "support"])
        for label, values in report.items():
            if isinstance(values, dict):
                writer.writerow([label, *(values[key] for key in ("precision", "recall", "f1-score", "support"))])
    matrix = confusion_matrix(actual, predicted, labels=indices)
    with (args.out / "confusion_matrix.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["Actual / predicted", *classes])
        writer.writerows([name, *row] for name, row in zip(classes, matrix))
    plot_confusion(matrix, classes, args.out / "confusion_matrix.png")
    with (args.out / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        header = ["image", "actual", "predicted", "confidence"]
        if dataset.source_overrides:
            header.append("additional_source_image")
        writer.writerow(header)
        for (path, _), target, prediction, score in zip(dataset.samples, actual, predicted, confidence):
            row = [path, classes[target], classes[prediction], score]
            if dataset.source_overrides:
                row.append(dataset.source_overrides.get(path, ""))
            writer.writerow(row)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
