# Confidence Calibration in LLMs

**Do language models know when they're wrong?**

This project compares three confidence signals in LLMs on medical multiple-choice questions and asks which one best predicts whether the model actually got the answer right — and whether the answer changes with model scale.

Inspired by [Bentegeac et al. (JMIR, 2025)](https://www.jmir.org/2025/1/e64348/) — reproduced and extended on open-weight models running fully locally.

---

## The Question

When a language model answers a question, there are multiple ways to measure how confident it is:

1. **Verbalized confidence** — ask the model to state a number ("My confidence is 85/100")
2. **Token probability** — look at the raw probability the model assigned to the answer letter (A/B/C/D) before generating anything
3. **Length-normalized log-likelihood (LNLL)** — average log-probability across all generated tokens in the response

Which signal best predicts correctness?

---

## The Method

- **Dataset:** MMLU medical subset (clinical knowledge, anatomy, medical genetics, professional medicine, college medicine, college biology) — ~1,100 questions total
- **Models:** `Qwen/Qwen2.5-1.5B-Instruct` and `meta-llama/Llama-3.1-8B-Instruct`, both running locally on Apple Silicon via MPS (Qwen in float32, Llama in bfloat16 to fit in unified memory)
- **Evaluation:** AUROC, Brier score, and ACE (adaptive calibration error) for each signal against ground-truth correctness

For each question, the model is queried twice:
1. **Token probability pass** — prompt asks for only the answer letter; logits over A/B/C/D are extracted before any generation
2. **Verbalized + LNLL pass** — prompt asks for full template output; verbalized confidence is parsed, LNLL computed over generated tokens

---

## Results

200 questions per model.

| Signal | Qwen 1.5B AUROC | Llama 3.1-8B AUROC |
|---|---|---|
| Accuracy | 67.5% | **71.0%** |
| Answer Token Log-Prob (paper method) | 0.729 | **0.863** |
| Token Probability | 0.754 | **0.808** |
| Length-Norm Log-Likelihood | 0.573 | **0.788** |
| LNLL Trimmed (answer-onward) | 0.567 | **0.774** |
| Verbalized Confidence | 0.522 | 0.565 |

**Key findings:**

- At both scales, **token probability substantially outperforms verbalized confidence** — the model's stated confidence number carries little to no signal about whether it actually got the answer right, replicating the paper's finding across model families.
- **Scale improves the internal signals but not the verbalized one.** Going from 1.5B to 8B parameters, LNLL jumps from barely-above-chance (0.573) to strongly discriminative (0.788), and token probability/answer log-prob both improve substantially. Verbalized confidence barely moves (0.522 → 0.565) — a bigger model knows more about its own correctness internally, but that knowledge doesn't surface when you just ask it to self-report.

---

## Figures

**Qwen2.5-1.5B-Instruct**

| Violin | ROC Curves | Calibration |
|---|---|---|
| ![violin](results/figures/violin.png) | ![roc](results/figures/roc.png) | ![calibration](results/figures/calibration.png) |

**Llama-3.1-8B-Instruct**

| Violin | ROC Curves | Calibration |
|---|---|---|
| ![violin](results/figures/llama3.1-8b/violin.png) | ![roc](results/figures/llama3.1-8b/roc.png) | ![calibration](results/figures/llama3.1-8b/calibration.png) |

---

## Repo Structure

```
confidence-calibration/
├── src/
│   ├── data.py        # load MMLU medical subset
│   ├── inference.py   # query model, collect all signals
│   ├── metrics.py     # AUROC, Brier, ACE
│   └── plots.py       # violin, ROC, calibration figures
├── scripts/
│   └── run.py         # end-to-end pipeline
├── results/
│   ├── results_llama3.1-8b.csv
│   └── figures/       # generated plots (per-model subfolder when --tag is used)
├── explainer.html     # plain-English explainer with diagrams
├── requirements.txt
└── TODO.md
```

---

## Running It

```bash
# 1. Clone and install
git clone https://github.com/molgorithm/confidence-calibration
cd confidence-calibration
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run (downloads ~3GB model on first run)
python scripts/run.py --n-samples 200

# 3. Resume if interrupted
python scripts/run.py --n-samples 200 --resume

# 4. Run a different (e.g. larger) model, saved separately
# --dtype bfloat16/float16 avoids OOM on large models with limited unified memory
# --tag suffixes the output files so they don't overwrite prior runs
hf auth login  # needed once for gated models like meta-llama/Llama-3.1-8B-Instruct
python scripts/run.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --dtype bfloat16 \
  --tag llama3.1-8b \
  --n-samples 200
```

Results are saved to `results/results.csv` (or `results/results_<tag>.csv` when `--tag` is set). Figures are saved to `results/figures/` (or `results/figures/<tag>/`).

---

## Reference

Bentegeac R, Le Guellec B, Kuchcinski G, Amouyel P, Hamroun A.
*Token Probabilities to Mitigate Large Language Model Overconfidence in Answering Medical Questions: Quantitative Study.*
J Med Internet Res 2025;27:e64348. DOI: 10.2196/64348
