# DILI README

Drug-induced liver injury (DILI) prediction from chemical structure combined with transporter-inhibition and cell-health imaging assay data, built on the ATOM Modeling PipeLine (AMPL) v1.8.0.

Compound-level DILI classification is binary, against the DILIst label. Three feature blocks go into the DILI classifiers, each used alone and in combination:

* **chem**: chemical descriptors
* **ch**: seven cell-health endpoints (CellCount, GSH, MitoStruct, MMP, NucArea, NucMask, ROS)
* **txptr**: inhibition of the BSEP, MRP3 and MRP4 transporters

## Pipeline

**1. Per-assay Upstream Models**
    • datasets/upstream_models/
            • best_models/<READOUT>/
            • predictions/<READOUT>_predictions.csv
**2. DILI Classifiers**
    • datasets/DILI_models/
            • best_models/DILI_imp | DILI_exp/
            • predictions/DILI_imp | DILI_exp
**3. Metrics + Figures**
    • best_models/dili_model_performance.csv
    • figures/


### Two development-data configurations

Both are evaluated on the **same 435-compound test set**.

| | development compounds | lives in |
|---|---|---|
| **imputed** | all 756, with missing assay values supplied by the upstream models | `DILI_imp` |
| **measured-only** | restricted to compounds with the measurements that feature combination needs | `DILI_exp` |

The 1,191 curated DILIst compounds split into 756 development + 435 test. The test set is every compound with no experimental measurement for any biological endpoint (244 DILI-positive, 191 DILI-negative) and is held out of all downstream fitting and hyperparameter selection.

Note:  *measured-only* and *imputed*, are notated here as `DILI_exp` and `DILI_imp`.
`dili_model_performance.csv` says `experimental` and `imputed`.

## Layout
| Path | Holds |
|---|---|
| `datasets/raw_datasets/` | per-readout hit tables as they came off the screen |
| `datasets/preprocessing_data/` | curation working files: tcpl DB output, SC/MC hit tables, transporter curation notebooks, curve-curation notes |
| `datasets/upstream_models/` | training data **for** the per-assay models (cell-health and transporter), plus their scaffold splits and featurized descriptor sets |
| `datasets/DILI_models/` | training data for the downstream DILI classifiers, `DILI_exp/` and `DILI_imp/` |
| `datasets/to_predict/` | the 435-compound evaluation set and the per-readout files of compounds needing imputation |
| `best_models/` | selected models as AMPL tarballs, their metadata/metrics JSON, and `dili_model_performance.csv` |
| `predictions/` | stored model calls: `<READOUT>_predictions.csv` for the upstream models, `DILI_exp/` and `DILI_imp/` for the classifiers |
| `figures/` | figure PNGs, with the code that builds them in `figures/code/` |

## Conventions worth knowing

* **Transporter activity columns.** Use the `_tcpl_adj` columns
  (`active_BSEP_tcpl_adj`, `active_MRP3_tcpl_adj`, `active_MRP4_tcpl_adj`). These are
  what the models were trained on.
* **CV metrics vs test metrics.** `best_train_*` and `best_valid_*` are fold-averaged
  across the five CV folds; `best_test_*` comes from the single refit production model.

## Environments

AMPL v1.8.0, run in two places:

* **Local (Apple Silicon)** — `.venv-mchip`, built with `make sync-mchip`
* **CoreHPC (UCSF)** — `.venv-cuda`, SLURM, Jupyter via Open OnDemand.

