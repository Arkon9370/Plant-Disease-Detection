import argparse
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/abdallahalidev/plantvillage-dataset?datasetVersionNumber=3"
PUBLISHED = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main"


def download(url, destination):
    if destination.exists():
        return
    print(f"Downloading {destination.name}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with urlopen(Request(url, headers={"User-Agent": "plant-disease-project/1.0"}), timeout=90) as source:
                shutil.copyfileobj(source, handle, length=1024 * 1024)
            temporary.replace(destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise


def main():
    parser = argparse.ArgumentParser(description="Download and extract Kaggle PlantVillage color images.")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--archive", type=Path, help="An already downloaded PlantVillage ZIP.")
    args = parser.parse_args()
    for name in ("color_train.txt", "color_test.txt"):
        download(f"{PUBLISHED}/splits/{name}", args.out / "splits" / name)
    download(f"{PUBLISHED}/leaf_grouping/leaf-map.json", args.out / "splits" / "leaf-map.json")
    archive = args.archive or args.out / "plantvillage.zip"
    if args.archive is None:
        download(KAGGLE, archive)
    with ZipFile(archive) as bundle:
        count = 0
        for entry in bundle.infolist():
            if entry.is_dir():
                continue
            parts = Path(entry.filename).parts
            if len(parts) >= 3 and parts[-3] == "color" and ".." not in parts[-2:]:
                target = args.out.joinpath(*parts[-3:])
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(entry) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                count += 1
        if not count:
            raise ValueError("No color images found in the ZIP.")
        print(f"Extracted {count:,} color images to {args.out / 'color'}.")


if __name__ == "__main__":
    main()
