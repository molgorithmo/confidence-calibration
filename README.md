# Confidence Calibration in LLMs

**Do language models know when they're wrong?**

This project compares three confidence signals in LLMs on medical multiple-choice questions and asks which one best predicts whether the model actually got the answer right.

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
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` running locally on Apple Silicon via MPS
- **Evaluation:** AUROC, Brier score, and ACE (adaptive calibration error) for each signal against ground-truth correctness

For each question, the model is queried twice:
1. **Token probability pass** — prompt asks for only the answer letter; logits over A/B/C/D are extracted before any generation
2. **Verbalized + LNLL pass** — prompt asks for full template output; verbalized confidence is parsed, LNLL computed over generated tokens

---

## Results

200 questions, `Qwen2.5-1.5B-Instruct`, accuracy: **67.5%**

| Signal | AUROC | 95% CI | Brier Score |
|---|---|---|---|
| Token Probability | **0.754** | [0.682 – 0.820] | 0.236 |
| LNLL Trimmed (answer-onward) | 0.567 | [0.487 – 0.644] | 0.252 |
| Length-Norm Log-Likelihood | 0.573 | [0.494 – 0.650] | 0.258 |
| Verbalized Confidence | 0.522 | [0.483 – 0.558] | 0.230 |

**Key finding:** Token probability (AUROC 0.754) substantially outperforms verbalized confidence (AUROC 0.522), which is near-random. The model's stated confidence number carries almost no signal about whether it actually got the answer right — replicating the paper's finding across a different model family.

---

## Figures

| Violin | ROC Curves | Calibration |
|---|---|---|
| ![violin](results/figures/violin.png) | ![roc](results/figures/roc.png) | ![calibration](results/figures/calibration.png) |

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
│   └── figures/       # generated plots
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
```

Results are saved to `results/results.csv`. Figures are saved to `results/figures/`.

---

## Reference

Bentegeac R, Le Guellec B, Kuchcinski G, Amouyel P, Hamroun A.
*Token Probabilities to Mitigate Large Language Model Overconfidence in Answering Medical Questions: Quantitative Study.*
J Med Internet Res 2025;27:e64348. DOI: 10.2196/64348
