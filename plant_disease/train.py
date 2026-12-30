import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from .model import ARCHITECTURES, build_model, load_model, save_model
from .preprocess import LeafDataset


def loader_for(dataset, batch_size, workers, shuffle=False, cuda=False, seed=42):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=cuda, persistent_workers=bool(workers),
                      generator=torch.Generator().manual_seed(seed))


def configure_stage(model, architecture, stage):
    model.requires_grad_(True)
    if architecture == "efficientnet_b0" and stage == "head":
        model.features.requires_grad_(False)
    if architecture == "efficientnet_b0" and stage == "fine_tune":
        for block in model.features[:5]:
            block.requires_grad_(False)


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None, amp=False):
    training = optimizer is not None
    model.train(training)
    if training:
        for block in model.features:
            if not any(parameter.requires_grad for parameter in block.parameters()):
                block.eval()
    totals = torch.zeros(2, device=device)
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            totals += torch.stack([loss.detach() * len(labels), (logits.argmax(1) == labels).sum()])
    return (totals / len(loader.dataset)).tolist()


def main():
    parser = argparse.ArgumentParser(description="Train a baseline CNN or fine-tune EfficientNet-B0.")
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/color"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=5, help="Baseline or fine-tuning epochs.")
    parser.add_argument("--head-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, help="Start from an existing best checkpoint.")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    manifest = json.loads(args.manifest.read_text())
    classes = manifest["classes"]
    train = loader_for(LeafDataset(args.data, manifest, "train", args.image_size, training=True),
                       args.batch_size, args.workers, shuffle=True, cuda=cuda, seed=args.seed)
    validation = loader_for(LeafDataset(args.data, manifest, "validation", args.image_size),
                            args.batch_size, args.workers, cuda=cuda)
    transfer = args.architecture == "efficientnet_b0"
    history_path = args.output.with_suffix(".history.json")
    if args.resume:
        model, checkpoint = load_model(args.resume, device)
        if (checkpoint["architecture"], checkpoint["classes"], checkpoint["image_size"]) != (
                args.architecture, classes, args.image_size):
            parser.error("Resume checkpoint architecture, classes or image size do not match.")
        if args.resume.resolve() != args.output.resolve():
            save_model(args.output, model, args.architecture, classes, args.image_size,
                       validation_accuracy=checkpoint["validation_accuracy"])
        history = json.loads(history_path.read_text()) if history_path.exists() else []
        best = checkpoint["validation_accuracy"]
    else:
        model = build_model(args.architecture, len(classes), pretrained=transfer).to(device)
        best = -1.0
        history = []
    model.to(memory_format=torch.channels_last)
    stages = [("baseline", args.epochs, 0.0015)]
    if transfer:
        stages = [("head", args.head_epochs, 0.003), ("fine_tune", args.epochs, 0.0005)]
    scaler = torch.amp.GradScaler(device.type, enabled=cuda)
    criterion = nn.CrossEntropyLoss()
    print(f"{args.architecture} on {device} • {len(train.dataset)} train / {len(validation.dataset)} validation",
          flush=True)
    for stage, epochs, lr in stages:
        if not epochs:
            continue
        configure_stage(model, args.architecture, stage)
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.15)
        for _ in range(epochs):
            start = perf_counter()
            loss, accuracy = run_epoch(model, train, device, criterion, optimizer, scaler, cuda)
            val_loss, val_accuracy = run_epoch(model, validation, device, criterion, amp=cuda)
            scheduler.step()
            entry = {"stage": stage, "epoch": len(history) + 1, "train_loss": loss,
                     "train_accuracy": accuracy, "val_loss": val_loss,
                     "val_accuracy": val_accuracy, "seconds": round(perf_counter() - start, 2)}
            history.append(entry)
            history_path.write_text(json.dumps(history, indent=2) + "\n")
            print(json.dumps(entry), flush=True)
            if val_accuracy > best:
                best = val_accuracy
                save_model(args.output, model, args.architecture, classes, args.image_size,
                           validation_accuracy=best, epoch=entry["epoch"], seed=args.seed)
        if stage == "head":
            best_model, _ = load_model(args.output, device)
            model.load_state_dict(best_model.state_dict())
            del best_model


if __name__ == "__main__":
    main()
