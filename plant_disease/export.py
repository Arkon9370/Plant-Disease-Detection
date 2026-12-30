import argparse
import json
from pathlib import Path

import torch
from torch import nn

from .model import load_model


class ExplainableModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        features = self.model.features(image)
        scores = self.model.classifier(self.model.avgpool(features).flatten(1))
        # For global average pooling followed by a linear classifier, the
        # channel-average gradient is the class weight divided by spatial area.
        classifier = self.model.classifier[-1]
        selected = classifier.weight[scores.argmax(dim=1)]
        area = features.shape[-2] * features.shape[-1]
        cam = (selected[:, :, None, None] * features).sum(dim=1).relu() / area
        return scores, cam


def main():
    parser = argparse.ArgumentParser(description="Export the classifier and Grad-CAM to ONNX.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=Path("artifacts/classifier.onnx"))
    args = parser.parse_args()
    model, checkpoint = load_model(args.checkpoint)
    size = checkpoint["image_size"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.onnx.export(ExplainableModel(model).eval(), torch.zeros((1, 3, size, size)),
                      args.out, input_names=["image"], output_names=["logits", "gradcam"],
                      opset_version=17, dynamo=False)
    info = {key: checkpoint[key] for key in ("architecture", "classes", "image_size")}
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
