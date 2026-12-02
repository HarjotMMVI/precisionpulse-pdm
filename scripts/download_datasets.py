"""CLI downloader for real industrial predictive maintenance datasets.

Usage:
    python scripts/download_datasets.py --dataset nasa_milling
    python scripts/download_datasets.py --dataset bosch_info
    python scripts/download_datasets.py --dataset cwru_info
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

NASA_MILLING_URL = (
    "https://data.nasa.gov/dataset/milling-wear/resource/"
    "823136a6-043e-4ad5-b392-8d4fc68d5ae1"
)
NASA_MILLING_DIRECT_ZIP = (
    "https://phm-datasets.s3.amazonaws.com/NASA/3.+Milling.zip"
)


def download_nasa_milling(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading NASA / UC Berkeley Milling Wear dataset to {out_dir} ...")
    try:
        with urlopen(NASA_MILLING_DIRECT_ZIP, timeout=120) as resp:
            raw = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            zf.extractall(out_dir)
        # Extract nested mill.zip if present
        for nested in out_dir.rglob("*.zip"):
            with zipfile.ZipFile(nested) as nz:
                nz.extractall(nested.parent)
        mats = list(out_dir.rglob("mill.mat"))
        if mats:
            print(f"Ready: {mats[0]}")
        else:
            print(f"Extracted files in {out_dir}. Verify mill.mat location.")
    except Exception as exc:
        print(f"Direct download failed ({exc}).")
        print("Download manually from either official source:")
        print(f"  1. NASA Open Data Portal: {NASA_MILLING_URL}")
        print("  2. Kaggle mirror: https://www.kaggle.com/datasets/vinayak123tyagi/milling-data-set-prognostic-data")
        print(f"Then extract mill.mat into: {out_dir}")


def print_bosch_instructions() -> None:
    print("Bosch CNC Machining Dataset (UCI ID 752 — Real 4-Axis CNC Milling):")
    print("  Official GitHub: https://github.com/boschresearch/CNC_Machining")
    print("  UCI Repository:  https://archive.ics.uci.edu/dataset/752/bosch+cnc+machining+dataset")
    print("  Kaggle Mirror:   https://www.kaggle.com/datasets/maximilianfellhuber/cnc-machining-data")
    print(f"Download and extract M01/M02/M03 folders into: {RAW_DIR / 'bosch_cnc'}")
    print("Then train with:")
    print("  python -m precisionpulse.models.train --mode real --bosch-dir data/raw/bosch_cnc")


def print_cwru_instructions() -> None:
    print("Case Western Reserve University (CWRU) Bearing Dataset:")
    print("  Official Portal: https://engineering.case.edu/bearingdatacenter")
    print("  12k Drive End:   https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data")
    print(f"Save .mat files into: {RAW_DIR / 'cwru_bearing'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real industrial PdM datasets")
    parser.add_argument(
        "--dataset",
        choices=["nasa_milling", "bosch_info", "cwru_info", "all"],
        default="nasa_milling",
    )
    args = parser.parse_args()
    if args.dataset in ("nasa_milling", "all"):
        download_nasa_milling(RAW_DIR / "nasa_milling")
    if args.dataset in ("bosch_info", "all"):
        print_bosch_instructions()
    if args.dataset in ("cwru_info", "all"):
        print_cwru_instructions()


if __name__ == "__main__":
    main()
