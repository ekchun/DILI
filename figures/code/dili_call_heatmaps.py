"""Clustered heatmaps of the DILI-positive/negative calls on the 435-compound evaluation set.

One figure per readout family:

  * experimental-readout models (6) - trained on measured assay values
  * imputed-readout models (7)      - trained on assay values predicted by the per-assay models

Rows are compounds, columns are models, each cell is that model's stored 0/1 call.
BSEP-containing models are deliberately excluded.

Each block is clustered on its own (Hamming distance, average linkage, optimal leaf
ordering) and gets its own row dendrogram. The two trees stay separate because the two
blocks were clustered separately.

No compound identifiers or SMILES are drawn or printed.

Inputs
  datasets/to_predict/435_with_moe_descriptors.csv  true DILIst labels, 435 compounds
  predictions/DILI_exp/*_exp_predictions.csv        calls of the experimental-readout models
  predictions/DILI_imp/*_DILIst_final.csv           calls of the imputed-readout models

Output
  figures/dili_calls_experimental.png
  figures/dili_calls_imputed.png

Run:  python dili_call_heatmaps.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage

from paths import OUT, PRED_EXP, PRED_IMP, TRUTH_435

# version and layout knob
VERSION = "v2"
BLOCK_GAP = 0.04   # vertical space between the two true-label blocks

# where things live
TRUTH = TRUTH_435
LABEL_COL = "DILIst_Classification"        # the true label column (experimental)
PRED_COL = "DILIst_Classification_pred"    # the predicted 0/1 call column

# which prediction file belongs to which model
EXPERIMENTAL = [
    ("ch",               PRED_EXP / "DILI_ch_exp_predictions.csv"),
    ("ch+txptr",         PRED_EXP / "DILI_all10_exp_predictions.csv"),
    ("moe+ch",           PRED_EXP / "DILI_chem_ch_exp_predictions.csv"),
    ("moe+txptr",        PRED_EXP / "DILI_chem_txptr_exp_predictions.csv"),
    ("moe+ch+txptr",     PRED_EXP / "DILI_moe_all_exp_predictions.csv"),
    ("txptr",            PRED_EXP / "DILI_txptr_exp_predictions.csv"),
]
IMPUTED = [
    ("ch",               PRED_IMP / "ch_DILIst_final.csv"),
    ("ch+txptr",         PRED_IMP / "ch_txptr_DILIst_final.csv"),
    ("moe",              PRED_IMP / "moe_DILIst_final.csv"),
    ("moe+ch",           PRED_IMP / "moe_ch_DILIst_final.csv"),
    ("moe+txptr",        PRED_IMP / "moe_txptr_DILIst_final.csv"),
    ("moe+ch+txptr",     PRED_IMP / "moe_ch_txptr_DILIst_final.csv"),
    ("txptr",            PRED_IMP / "txptr_DILIst_final.csv"),
]

# colors
CALL = ["#eeeeee", "#1f4e79"]                 # predicted DILI-negative, DILI-positive
LABEL = {0: "#9e9e9e", 1: "#e07b00"}          # true DILI-negative, true DILI-positive
ERROR = {"none": "#ffffff", "fp": "#c51b7d", "fn": "#1b9e77"}
META = "#6b6b6b"                              # muted grey for dendrograms and side text

# plot style
BASE, ANNOT, TICK = 9, 8, 7
plt.rcParams.update({
    "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE,
    "legend.fontsize": ANNOT, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# Column widths: row dendrogram, true-label strip, error strip, heatmap.
WIDTHS = [0.46, 0.045, 0.045, 1]


def load_truth():
    """True DILIst labels for the 435 evaluation compounds, indexed by compound id."""
    return pd.read_csv(TRUTH, usecols=["compound_id", LABEL_COL]).set_index("compound_id")[LABEL_COL]


def load_calls(models, index):
    """Build the compounds x models matrix of 0/1 calls, in the order given by `index`."""
    cols = {}
    for name, path in models:
        s = pd.read_csv(path).set_index("compound_id")[PRED_COL]
        cols[name] = s
    X = pd.DataFrame(cols).loc[index]
    assert not X.isna().any().any(), "every model must have a call for every compound"
    return X.astype(int)


def flag_consistent_errors(X, y):
    """Label each compound 'fp', 'fn' or 'none'.

    A compound is a *consistent* error when at least N-1 of the N models get it wrong,
    where N is the number of models in this family. This matches the >= 8 of 9 threshold
    used in the group's earlier call heatmaps.
    """
    n_models = X.shape[1]
    k = n_models - 1
    n_positive_calls = X.sum(axis=1)                  # how many models said "DILI-positive"
    err = pd.Series("none", index=X.index)
    err[(y == 0) & (n_positive_calls >= k)] = "fp"    # truly negative, called positive
    err[(y == 1) & (n_models - n_positive_calls >= k)] = "fn"   # truly positive, called negative
    return err


def cluster_block(frame):
    """Linkage and leaf order for one block of rows.

    Hamming distance counts how many calls two rows disagree on, which is the natural
    metric for 0/1 data. `optimal_ordering` rotates branches so that adjacent leaves are
    as similar as possible, which makes the blocks in the picture easier to read.
    """
    Z = linkage(frame.values.astype(float), "average", metric="hamming", optimal_ordering=True)
    return Z, [frame.index[i] for i in dendrogram(Z, no_plot=True)["leaves"]]


def draw(models, family_name, filename, y):
    """Draw and save one family's heatmap."""
    X = load_calls(models, y.index)
    n_models = X.shape[1]
    k = n_models - 1
    err = flag_consistent_errors(X, y)
    n_fp, n_fn = int((err == "fp").sum()), int((err == "fn").sum())

    # Column order
    col_Z = linkage(X.T.values.astype(float), "average", metric="hamming", optimal_ordering=True)
    col_order = [X.columns[i] for i in dendrogram(col_Z, no_plot=True)["leaves"]]

    # Row order
    pos_Z, pos_rows = cluster_block(X.loc[y == 1, col_order])
    neg_Z, neg_rows = cluster_block(X.loc[y == 0, col_order])
    blocks = [(pos_Z, pos_rows, "true DILI-positive"), (neg_Z, neg_rows, "true DILI-negative")]

    # layout
    fig = plt.figure(figsize=(7.2, 9.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.13, 1], hspace=0.035,
                             left=0.175, right=0.975, top=0.915, bottom=0.215)
    body = outer[1].subgridspec(2, 4, width_ratios=WIDTHS,
                                height_ratios=[len(pos_rows), len(neg_rows)],
                                wspace=0.05, hspace=BLOCK_GAP)
    top = outer[0].subgridspec(1, 4, width_ratios=WIDTHS, wspace=0.05)

    ax_tree = fig.add_subplot(top[0, 3])
    dendrogram(col_Z, ax=ax_tree, color_threshold=0, above_threshold_color=META, no_labels=True)
    ax_tree.set_axis_off()

    for i, (block_Z, rows, label) in enumerate(blocks):
        ax_rows = fig.add_subplot(body[i, 0])
        dendrogram(block_Z, ax=ax_rows, orientation="left", color_threshold=0,
                   above_threshold_color=META, no_labels=True)

        ax_rows.set_ylim(10 * len(rows), 0)
        ax_rows.set_axis_off()

        pos = ax_rows.get_position()
        fig.text(0.012, (pos.y0 + pos.y1) / 2, f"{label}\n(n = {len(rows)})",
                 ha="left", va="center", fontsize=TICK, color=META)

        ax_true = fig.add_subplot(body[i, 1])
        ax_true.imshow(y.loc[rows].values.reshape(-1, 1), aspect="auto", rasterized=True,
                       cmap=ListedColormap([LABEL[0], LABEL[1]]), vmin=0, vmax=1)
        ax_true.set_xticks([]); ax_true.set_yticks([])

        ax_err = fig.add_subplot(body[i, 2])
        ax_err.imshow(err.loc[rows].map({"none": 0, "fp": 1, "fn": 2}).values.reshape(-1, 1),
                      aspect="auto", rasterized=True, vmin=0, vmax=2,
                      cmap=ListedColormap([ERROR["none"], ERROR["fp"], ERROR["fn"]]))
        ax_err.set_xticks([]); ax_err.set_yticks([])

        ax = fig.add_subplot(body[i, 3])
        ax.imshow(X.loc[rows, col_order].values, aspect="auto", rasterized=True,
                  interpolation="nearest", cmap=ListedColormap(CALL), vmin=0, vmax=1)
        ax.set_yticks([])
        if i == len(blocks) - 1:                 # tick labels on the bottom block only
            ax.set_xticks(range(n_models)); ax.set_xticklabels(col_order, rotation=90)
            ax_true.set_xticks([0]); ax_true.set_xticklabels(["true label"], rotation=90)
            ax_err.set_xticks([0]); ax_err.set_xticklabels(["consistent error"], rotation=90)
        else:
            ax.set_xticks([])

    handles = [
        Patch(facecolor=CALL[1], label="predicted DILI-positive"),
        Patch(facecolor=CALL[0], edgecolor="k", lw=0.4, label="predicted DILI-negative"),
        Patch(facecolor=LABEL[1], label=f"true DILI-positive ({int((y == 1).sum())})"),
        Patch(facecolor=LABEL[0], label=f"true DILI-negative ({int((y == 0).sum())})"),
        Patch(facecolor=ERROR["fp"], label=f"consistent FP, \u2265{k}/{n_models} ({n_fp})"),
        Patch(facecolor=ERROR["fn"], label=f"consistent FN, \u2265{k}/{n_models} ({n_fn})"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.005), ncol=2,
               frameon=False, handlelength=1.1, handletextpad=0.5, columnspacing=2.0)
    fig.suptitle(f"{family_name} DILI models", x=0.010, ha="left", y=0.988)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / filename
    fig.savefig(path)
    plt.close(fig)
    print(f"{family_name}: {n_models} models, consistent FP {n_fp}, FN {n_fn} "
          f"(>= {k}/{n_models}); positive {len(pos_rows)}, negative {len(neg_rows)} -> {path}")


if __name__ == "__main__":
    y = load_truth()
    print(f"{len(y)} compounds: {int((y == 1).sum())} DILI-positive, {int((y == 0).sum())} negative")
    draw(EXPERIMENTAL, "Experimental-readout", f"dili_calls_experimental_{VERSION}.png", y)
    draw(IMPUTED, "Imputed-readout", f"dili_calls_imputed_{VERSION}.png", y)
