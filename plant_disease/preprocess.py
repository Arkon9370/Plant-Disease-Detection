import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from PIL import Image
from torch.utils.data import Dataset

from .model import image_transform

SPLITS = ("train", "validation", "test")
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


class LeafDataset(Dataset):
    def __init__(self, root, manifest, split, size, training=False):
        self.root = Path(root)
        self.classes = manifest["classes"]
        labels = {name: index for index, name in enumerate(self.classes)}
        self.samples = [(path, labels[Path(path).parts[0]]) for path in manifest[split]]
        additional = manifest.get("additional_source", {})
        self.additional_root = self.root / additional.get("root", ".")
        self.source_overrides = additional.get("overrides", {})
        self.transform = image_transform(size, training=training)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        source = self.source_overrides.get(path)
        file = self.root / path if source is None else self.additional_root / source
        with Image.open(file) as image:
            return self.transform(image.convert("RGB")), label


def official_paths(path):
    return {
        Path(*Path(line.strip()).parts[-2:]).as_posix()
        for line in path.read_text().splitlines() if line.strip()
    }


def label_key(label):
    return "".join(character for character in label.casefold() if character.isalnum())


def index_additional_images(root):
    files = [path.relative_to(root) for path in root.rglob("*") if path.is_file()]
    images = [path for path in files if path.suffix.lower() in IMAGE_TYPES]
    if not images:
        raise ValueError(f"No supported leaf images under {root}.")
    indexed = {}
    # Prefer the shallowest copy when an archive includes two copies of a folder.
    for path in sorted(images, key=lambda path: (len(path.parts), path.as_posix())):
        key = (label_key(path.parent.name), hashlib.sha256((root / path).read_bytes()).digest())
        indexed.setdefault(key, path.as_posix())
    return indexed, len(images), len(files) - len(images)


def build_manifest(root, splits, seed, additional_root=None):
    images = {
        path.relative_to(root).as_posix()
        for path in root.glob("*/*") if path.is_file() and path.suffix.lower() in IMAGE_TYPES
    }
    if not images:
        raise ValueError(f"No leaf images under {root}. Point to the color directory.")
    development = official_paths(splits / "color_train.txt")
    held_out = official_paths(splits / "color_test.txt")
    if development & held_out:
        raise ValueError("The published split files overlap.")
    # Archive versions differ by filename case and a handful of images.
    lookup = {path.casefold(): path for path in sorted(images)}
    development = {lookup[path.casefold()] for path in development if path.casefold() in lookup}
    held_out = {lookup[path.casefold()] for path in held_out if path.casefold() in lookup}
    coverage = (len(development) + len(held_out)) / len(images)
    if coverage < 0.97 or len({Path(x).parts[0] for x in held_out}) != 38:
        raise ValueError(f"Only {coverage:.1%} of images matched the published 38-class split files.")
    leaf_groups = json.loads((splits / "leaf-map.json").read_text())
    groups = defaultdict(lambda: defaultdict(list))
    for path in sorted(development):
        label, name = path.split("/", 1)
        identifier = Path(name).stem.rsplit("___", 1)[-1].split("copy", 1)[0].strip().lower()
        candidates = leaf_groups.get(identifier, [])
        group = next((key for key in candidates if key.startswith(label + ":::")), None)
        groups[label][group or identifier].append(path)
    result = {"classes": sorted(groups), "seed": seed, "unmatched": len(images - development - held_out),
              "train": [], "validation": [], "test": sorted(held_out)}
    rng = Random(seed)
    for label in sorted(groups):
        candidates = list(groups[label].values())
        rng.shuffle(candidates)
        count = max(1, round(len(candidates) * 0.1))
        for index, paths in enumerate(candidates):
            result["validation" if index < count else "train"].extend(paths)
    # Some byte-identical photos have different filenames. Keep the published
    # test set intact and remove copies from the other partitions.
    seen = set()
    additional_index, file_count, non_images = (
        index_additional_images(additional_root) if additional_root is not None else ({}, 0, 0)
    )
    matched = set()
    overrides = {}
    result["cross_split_duplicates_removed"] = {}
    for split in reversed(SPLITS):
        retained = []
        fingerprints = set()
        for path in result[split]:
            fingerprint = hashlib.sha256((root / path).read_bytes()).digest()
            if fingerprint not in seen:
                retained.append(path)
                fingerprints.add(fingerprint)
                key = (label_key(Path(path).parts[0]), fingerprint)
                if key in additional_index:
                    overrides[path] = additional_index[key]
                    matched.add(key)
        result["cross_split_duplicates_removed"][split] = len(result[split]) - len(retained)
        result[split] = retained
        seen.update(fingerprints)
    if additional_root is not None:
        result["additional_source"] = {
            "root": Path(os.path.relpath(additional_root.resolve(), root.resolve())).as_posix(),
            "image_files": file_count,
            "ignored_non_images": non_images,
            "unique_images_by_label": len(additional_index),
            "unmatched_unique_images": len(additional_index) - len(matched),
            "split_counts": {split: sum(path in overrides for path in result[split]) for split in SPLITS},
            "overrides": overrides,
        }
    if any(set(Counter(Path(path).parts[0] for path in result[split])) != set(result["classes"])
           for split in SPLITS):
        raise ValueError("Every class needs examples in train, validation and test.")
    return result


def main():
    parser = argparse.ArgumentParser(description="Prepare published PlantVillage splits.")
    parser.add_argument("--data", type=Path, default=Path("data/color"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--additional-data", type=Path,
                        help="Use byte-identical, label-matched copies from a second PlantVillage archive.")
    args = parser.parse_args()
    result = build_manifest(args.data, args.splits, args.seed, args.additional_data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print({split: len(result[split]) for split in SPLITS} | {
        "unmatched": result["unmatched"],
        "cross_split_duplicates_removed": result["cross_split_duplicates_removed"],
    }, flush=True)
    if "additional_source" in result:
        print({key: value for key, value in result["additional_source"].items()
               if key != "overrides"}, flush=True)


if __name__ == "__main__":
    main()
