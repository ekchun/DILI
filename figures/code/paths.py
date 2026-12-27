"""Paths for the DILI-2026 figure code.
Every figure script and notebook in this directory imports its paths from here.

Scripts:   `from paths import OUT, PERF`  - works from any working directory.
Notebooks: the same import, but run the notebook from this directory (`figures/code/`),
           which is where Jupyter picks `paths.py` up from.
"""

from pathlib import Path

# This file sits at <repo>/figures/code/, so the repo root is two levels up.
REPO = Path(__file__).resolve().parents[2]

# --- metrics -----------------------------------------------------------------------
PERF = REPO / "best_models" / "dili_model_performance.csv"

# --- the 435-compound evaluation set ------------------------------------------------
TRUTH_435 = REPO / "datasets" / "to_predict" / "435_with_moe_descriptors.csv"

# --- stored model calls --------------------------------------------------------------
PRED_EXP = REPO / "predictions" / "DILI_exp"     # models trained on measured readouts
PRED_IMP = REPO / "predictions" / "DILI_imp"     # models trained on imputed readouts

# --- source datasets, for actives / compounds-scored counts ---------------------------
# (these counts are not in the performance CSV, so the datasets are read directly)
UPSTREAM = REPO / "datasets" / "upstream_models"
CELLHEALTH = UPSTREAM / "cellhealth_data"

TXPTR_DATA = UPSTREAM / "transporter_data" / "transporters_pIC50_add_valid.csv"
MMP_DATA = CELLHEALTH / "MMPclean.csv"
ROS_DATA = CELLHEALTH / "ROS_hits_up_class_cur.csv"
CELL_DATA = CELLHEALTH / "cell_health_MT.csv"

# --- where figures are written ---------------------------------------------------------
OUT = REPO / "figures"
