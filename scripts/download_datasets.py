"""Download and extract the two public Kaggle skin cancer datasets into data/."""

import argparse
from pathlib import Path
import sys
import zipfile

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "malignant_vs_benign": {
        "slug": "fanconic/skin-cancer-malignant-vs-benign",
        "target_dir": PROJECT_ROOT / "data" / "malignant_vs_benign",
    },
    "ham10000": {
        "slug": "kmader/skin-cancer-mnist-ham10000",
        "target_dir": PROJECT_ROOT / "data" / "ham10000",
    },
}


class DatasetDownloader:
    """Downloads public Kaggle dataset archives and extracts them cleanly."""

    BASE_URL = "https://www.kaggle.com/api/v1/datasets/download"

    def download_and_extract(
        self, name: str, keep_zip: bool = False, force: bool = False
    ) -> Path:
        if name not in DATASETS:
            raise ValueError(f"Unknown dataset '{name}'. Available: {list(DATASETS.keys())}")

        info = DATASETS[name]
        target_dir: Path = info["target_dir"]
        if target_dir.exists() and any(target_dir.iterdir()) and not force:
            print(f"[SKIP] '{name}' already exists at {target_dir}")
            return target_dir

        target_dir.mkdir(parents=True, exist_ok=True)
        zip_path = target_dir.parent / f"{name}.zip"
        url = f"{self.BASE_URL}/{info['slug']}"

        if not zip_path.exists() or force:
            print(f"[DOWNLOAD] {info['slug']} -> {zip_path}")
            with requests.get(url, stream=True, allow_redirects=True, timeout=60) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("Content-Length", 0))
                with (
                    open(zip_path, "wb") as f,
                    tqdm(
                        total=total_bytes,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=name,
                    ) as pbar,
                ):
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
        else:
            print(f"[REUSE] Found existing archive {zip_path}")

        print(f"[EXTRACT] Extracting {zip_path} -> {target_dir}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.infolist()
            # Skip redundant CSV pixel dumps and lowercase duplicate folders in HAM10000
            filtered = [
                m
                for m in members
                if not m.filename.lower().startswith("hmnist_")
                and not m.filename.startswith("ham10000_images_part_")
            ]
            skipped_corrupt = []
            for member in tqdm(filtered, desc=f"extract:{name}"):
                try:
                    zf.extract(member, target_dir)
                except (zipfile.BadZipFile, Exception):
                    # Fallback to lowercase duplicate entry if present in HAM10000 archive
                    alt_name = member.filename.replace("HAM10000_images_part_", "ham10000_images_part_")
                    try:
                        data = zf.read(alt_name)
                        out_path = target_dir / member.filename
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        out_path.write_bytes(data)
                    except Exception:
                        skipped_corrupt.append(member.filename)
            if skipped_corrupt:
                print(f"[WARN] Skipped {len(skipped_corrupt)} corrupt entries: {skipped_corrupt[:5]}")

        if not keep_zip and zip_path.exists():
            zip_path.unlink()
            print(f"[CLEANUP] Removed temporary archive {zip_path.name}")

        print(f"[DONE] '{name}' ready at {target_dir}")
        return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CMPE 460 skin cancer datasets.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["all", "malignant_vs_benign", "ham10000"],
        help="Which dataset to download.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    args = parser.parse_args()

    downloader = DatasetDownloader()
    targets = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    for name in targets:
        downloader.download_and_extract(name, force=args.force)


if __name__ == "__main__":
    main()
