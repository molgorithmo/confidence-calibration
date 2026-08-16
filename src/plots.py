import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from sklearn.metrics import roc_curve, roc_auc_score

from .metrics import minmax_normalize

SIGNALS = {
    "token_probability": "Token Probability",
    "verbalized_confidence": "Verbalized Confidence",
    "lnll": "Length-Norm Log-Likelihood",
}

COLORS = {
    "Token Probability": "#E07B39",
    "Verbalized Confidence": "#2C7BB6",
    "Length-Norm Log-Likelihood": "#1A9641",
}

PALETTE = {"Correct": "#2C7BB6", "Incorrect": "#D7191C"}


def _prep(df):
    out = df.copy()
    out["verbalized_confidence"] = out["verbalized_confidence"].fillna(
        out["verbalized_confidence"].median()
    )
    out["lnll_norm"] = minmax_normalize(out["lnll"].values)
    out["vc_norm"] = out["verbalized_confidence"] / 100.0
    out["outcome"] = out["correct"].map({1: "Correct", 0: "Incorrect"})
    return out


def plot_violin(df, out_dir):
    df = _prep(df)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(
        "Confidence Signal Distributions by Answer Correctness",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    pairs = [
        ("vc_norm", "Verbalized Confidence (normalised)"),
        ("token_probability", "Token Probability"),
        ("lnll_norm", "Length-Norm Log-Likelihood (normalised)"),
    ]

    for ax, (col, label) in zip(axes, pairs):
        sns.violinplot(
            data=df,
            x="outcome",
            y=col,
            palette=PALETTE,
            order=["Correct", "Incorrect"],
            inner="box",
            ax=ax,
        )
        ax.set_xlabel("")
        ax.set_ylabel(label, fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = Path(out_dir) / "violin.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_roc(df, out_dir):
    df = _prep(df)
    y_true = df["correct"].values

    signal_cols = {
        "Verbalized Confidence": df["vc_norm"].values,
        "Token Probability": df["token_probability"].values,
        "Length-Norm Log-Likelihood": df["lnll_norm"].values,
    }

    fig, ax = plt.subplots(figsize=(6, 6))

    for name, scores in signal_cols.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})", color=COLORS[name], lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.50)")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves — Predicting Correct Answer", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = Path(out_dir) / "roc.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_calibration(df, out_dir, n_bins=10):
    df = _prep(df)
    y_true = df["correct"].values.astype(float)

    signal_cols = {
        "Verbalized Confidence": df["vc_norm"].values,
        "Token Probability": df["token_probability"].values,
        "Length-Norm Log-Likelihood": df["lnll_norm"].values,
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    fig.suptitle(
        "Calibration Plots (perfect calibration = dashed diagonal)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    for ax, (name, scores) in zip(axes, signal_cols.items()):
        bins = np.linspace(0, 1, n_bins + 1)
        bin_centres, bin_accs, bin_counts = [], [], []

        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (scores >= lo) & (scores < hi)
            if mask.sum() == 0:
                continue
            bin_centres.append((lo + hi) / 2)
            bin_accs.append(y_true[mask].mean())
            bin_counts.append(mask.sum())

        bin_centres = np.array(bin_centres)
        bin_accs = np.array(bin_accs)

        ax.bar(
            bin_centres,
            bin_accs,
            width=0.08,
            color=COLORS[name],
            alpha=0.7,
            label="Actual accuracy",
        )
        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence", fontsize=10)
        ax.set_ylabel("Accuracy", fontsize=10)
        ax.set_title(name, fontsize=11)
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = Path(out_dir) / "calibration.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_all(df, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    plot_violin(df, out_dir)
    plot_roc(df, out_dir)
    plot_calibration(df, out_dir)
