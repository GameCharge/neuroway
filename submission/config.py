"""Shared configuration and paths for NeuroWay hackathon submission scripts."""

from __future__ import annotations

import os
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_ROOT = WORKSPACE_ROOT / "submission"

DEFAULT_DATASET_ROOT = Path(r"C:\Users\Евгений\OneDrive\Рабочий стол\Слайдер NeuroArt")
DATASET_ROOT = Path(os.environ.get("NEUROART_DATA_DIR", str(DEFAULT_DATASET_ROOT)))

MOD1_DIR = DATASET_ROOT / "NeuroArt_Module_1" / "01_Visual_Audio"
MOD2_DIR = DATASET_ROOT / "NeuroArt_Module_2" / "02_Analytics"
MOD3_DIR = DATASET_ROOT / "NeuroArt_Module_3" / "03_Archive_Synthesis"

OUT_MOD1 = SUBMISSION_ROOT / "module_1"
OUT_MOD2 = SUBMISSION_ROOT / "module_2"
OUT_MOD3 = SUBMISSION_ROOT / "module_3"
OUT_REPORT = SUBMISSION_ROOT / "report"
OUT_FIGURES = OUT_REPORT / "figures"

for _d in (OUT_MOD1, OUT_MOD2, OUT_MOD3, OUT_REPORT, OUT_FIGURES):
    _d.mkdir(parents=True, exist_ok=True)
