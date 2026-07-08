#!/usr/bin/env python3
"""CLI entry point for the EDA pipeline. Thin wrapper around
src/utils/eda_utils.CarotidEDA.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.eda_utils import CarotidEDA

if __name__ == "__main__":
    eda = CarotidEDA(
        clinical_path="/home/jupyter-truongnn/MS-2025/FinalProjectIT2039/clinical_carotid_dataset_v3/carotid_clinical_dataset_300cases.csv",
        images_path="/home/jupyter-truongnn/MS-2025/FinalProjectIT2039/clinical_carotid_dataset_v3/CAROTID_IMAGES"
    )
    eda.run_full_eda(figures_dir="./results/figures", metrics_dir="./results/metrics")
