import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss


def bootstrap_auroc(y_true, y_score, n_bootstrap=1000, ci=0.95):
    rng = np.random.RandomState(42)
    n = len(y_true)
    aucs = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    alpha = (1 - ci) / 2
    return np.mean(aucs), (np.percentile(aucs, alpha * 100), np.percentile(aucs, (1 - alpha) * 100))


def compute_ace(y_true, y_score, n_bins=10):
    """Adaptive calibration error with equal-frequency binning."""
    n = len(y_true)
    order = np.argsort(y_score)
    y_score_s = y_score[order]
    y_true_s = y_true[order]

    bin_size = max(n // n_bins, 1)
    ace = 0.0
    for i in range(n_bins):
        lo = i * bin_size
        hi = lo + bin_size if i < n_bins - 1 else n
        if hi <= lo:
            continue
        avg_conf = y_score_s[lo:hi].mean()
        avg_acc = y_true_s[lo:hi].mean()
        ace += abs(avg_conf - avg_acc) * ((hi - lo) / n)
    return ace


def minmax_normalize(arr):
    lo, hi = arr.min(), arr.max()
    if hi == lo:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def evaluate(y_true, y_score_raw, name):
    y_true = np.asarray(y_true, dtype=float)
    y_score_raw = np.asarray(y_score_raw, dtype=float)

    valid = ~np.isnan(y_score_raw)
    y_true_v = y_true[valid]
    y_score_v = y_score_raw[valid]

    # Normalise to [0, 1] for Brier / ACE (AUROC only needs ranking)
    y_score_01 = minmax_normalize(y_score_v)

    auroc, (ci_lo, ci_hi) = bootstrap_auroc(y_true_v, y_score_v)
    brier = brier_score_loss(y_true_v, y_score_01)
    ace = compute_ace(y_true_v, y_score_01)

    return {
        "signal": name,
        "auroc": auroc,
        "auroc_ci_lo": ci_lo,
        "auroc_ci_hi": ci_hi,
        "brier": brier,
        "ace": ace,
        "n_valid": int(valid.sum()),
        "n_total": len(y_true),
    }


def evaluate_all(df):
    y_true = df["correct"].values.astype(float)

    return [
        evaluate(y_true, df["token_probability"].values, "Token Probability"),
        evaluate(y_true, df["verbalized_confidence"].values, "Verbalized Confidence"),
        evaluate(y_true, df["lnll"].values, "Length-Norm Log-Likelihood"),
        evaluate(y_true, df["lnll_trimmed"].values, "LNLL Trimmed (answer-onward)"),
        evaluate(y_true, df["answer_token_logprob"].values, "Answer Token Log-Prob (paper method, verbalized context)"),
    ]
