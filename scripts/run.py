"""
End-to-end pipeline:
  1. Load MMLU medical subset
  2. Load model
  3. Collect three confidence signals per question
  4. Evaluate and print metrics
  5. Save results CSV and figures
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_mmlu_medical, get_correct_label
from src.inference import load_model, get_all_signals
from src.metrics import evaluate_all
from src.plots import plot_all

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="HuggingFace model ID",
    )
    p.add_argument(
        "--n-samples",
        type=int,
        default=200,
        help="Number of questions to evaluate (None = all ~1100)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing results.csv if present",
    )
    p.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16", "float16"],
        help="Model weight dtype (use bfloat16/float16 for larger models to fit memory)",
    )
    p.add_argument(
        "--tag",
        default=None,
        help="Suffix for output files (results_<tag>.csv) to avoid overwriting other runs",
    )
    return p.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    figures_dir = FIGURES_DIR / args.tag if args.tag else FIGURES_DIR
    figures_dir.mkdir(exist_ok=True, parents=True)

    suffix = f"_{args.tag}" if args.tag else ""
    results_path = RESULTS_DIR / f"results{suffix}.csv"

    # Resume from checkpoint if requested
    done_indices = set()
    rows = []
    if args.resume and results_path.exists():
        existing = pd.read_csv(results_path)
        done_indices = set(existing["idx"].tolist())
        rows = existing.to_dict("records")
        print(f"Resuming: {len(done_indices)} questions already done.")

    print("Loading dataset...")
    dataset = load_mmlu_medical()
    if args.n_samples:
        dataset = dataset.select(range(min(args.n_samples, len(dataset))))

    dtype = getattr(torch, args.dtype)
    print(f"Loading model: {args.model} (dtype={args.dtype})")
    model, tokenizer = load_model(args.model, dtype=dtype)

    for i, sample in enumerate(tqdm(dataset, desc="Evaluating")):
        if i in done_indices:
            continue

        correct_label = get_correct_label(sample)

        try:
            signals = get_all_signals(model, tokenizer, sample)
        except Exception as e:
            print(f"\n[!] Sample {i} failed: {e}")
            continue

        rows.append(
            {
                "idx": i,
                "subject": sample["subject"],
                "correct_label": correct_label,
                "predicted_label": signals["predicted_label"],
                "correct": int(signals["predicted_label"] == correct_label)
                if signals["predicted_label"]
                else None,
                "token_probability": signals["token_probability"],
                "verbalized_confidence": signals["verbalized_confidence"],
                "lnll": signals["lnll"],
                "lnll_trimmed": signals["lnll_trimmed"],
                "answer_token_logprob": signals["answer_token_logprob"],
            }
        )

        # Save checkpoint every 10 samples
        if (i + 1) % 10 == 0:
            pd.DataFrame(rows).to_csv(results_path, index=False)

    df = pd.DataFrame(rows).dropna(subset=["correct"])
    df["correct"] = df["correct"].astype(int)
    df.to_csv(results_path, index=False)

    print(f"\nResults saved to {results_path}")
    print(f"Accuracy: {df['correct'].mean():.1%} ({df['correct'].sum()}/{len(df)})")
    print(
        f"Verbalized confidence parse rate: "
        f"{df['verbalized_confidence'].notna().mean():.1%}"
    )

    print("\n--- Metrics ---")
    metrics = evaluate_all(df)
    for m in metrics:
        print(
            f"{m['signal']:35s}  "
            f"AUROC={m['auroc']:.3f} [{m['auroc_ci_lo']:.3f}–{m['auroc_ci_hi']:.3f}]  "
            f"Brier={m['brier']:.3f}  ACE={m['ace']:.3f}  "
            f"(n={m['n_valid']})"
        )

    print("\nGenerating figures...")
    plot_all(df, figures_dir)
    print("Done.")


if __name__ == "__main__":
    main()
