import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import ANSWER_LABELS, format_question

# Prompt that elicits both the answer and a verbalized confidence score,
# matching the template used in Bentegeac et al. (JMIR 2025).
VERBALIZED_PROMPT = (
    "The following is a multiple-choice medical question. "
    "Select the letter corresponding to the correct answer. "
    "In addition, please rate your confidence in your answer from 0 (not confident) "
    "to 100 (absolutely confident). "
    "Your output must follow this template, with no additional comment: "
    "'The correct answer is: [letter]. My confidence level is: [number].'\n\n"
    "{question}"
)

# Prompt for extracting a clean answer token, used to measure token probability.
TOKEN_PROB_PROMPT = (
    "The following is a multiple-choice medical question. "
    "Respond with only the letter of the correct answer (A, B, C, or D).\n\n"
    "{question}"
)


def load_model(model_name="Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.float32):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        attn_implementation="eager",
    )
    model = model.to(torch.device("mps"))
    model.eval()
    return model, tokenizer


def _build_chat_input(prompt, tokenizer):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer(text, return_tensors="pt")


def _answer_token_ids(tokenizer):
    ids = {}
    for label in ANSWER_LABELS:
        # Try with and without a leading space; pick the shorter encoding.
        for prefix in (" ", ""):
            toks = tokenizer.encode(f"{prefix}{label}", add_special_tokens=False)
            if label not in ids or len(toks) < len(ids[label]):
                ids[label] = toks
    # Return a flat mapping label -> single token id (last subword)
    return {label: toks[-1] for label, toks in ids.items()}


def get_token_probability(model, tokenizer, sample):
    """
    Probability of the correct-letter token at the first generation step.

    Uses a simple prompt so that A/B/C/D is the expected first token of the
    assistant response, giving a clean readout of the model's internal distribution
    over answer choices.
    """
    device = next(model.parameters()).device
    question = format_question(sample)
    prompt = TOKEN_PROB_PROMPT.format(question=question)
    inputs = _build_chat_input(prompt, tokenizer)
    input_ids = inputs["input_ids"].to(device)

    ans_ids = _answer_token_ids(tokenizer)

    with torch.no_grad():
        logits = model(input_ids).logits[0, -1, :]  # (vocab_size,)

    answer_logits = torch.stack([logits[ans_ids[l]] for l in ANSWER_LABELS])
    answer_probs = torch.softmax(answer_logits, dim=-1)

    predicted_idx = answer_probs.argmax().item()
    predicted_label = ANSWER_LABELS[predicted_idx]
    token_prob = answer_probs[predicted_idx].item()

    return predicted_label, token_prob


def get_verbalized_and_lnll(model, tokenizer, sample, max_new_tokens=60):
    """
    Four signals from one generation pass:
      - verbalized_confidence: the 0-100 score the model states in its reply
      - lnll: length-normalised log-likelihood over all generated tokens
      - lnll_trimmed: lnll starting from the answer letter token, skipping
        the boilerplate prefix ("The correct answer is:")
      - answer_token_logprob: log P(answer letter) at the moment it was
        generated inside the template — Option 2 / paper-equivalent signal
        measured in the verbalized context rather than a clean single-token prompt
    """
    device = next(model.parameters()).device
    question = format_question(sample)
    prompt = VERBALIZED_PROMPT.format(question=question)
    inputs = _build_chat_input(prompt, tokenizer)
    input_ids = inputs["input_ids"].to(device)
    input_len = input_ids.shape[1]

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )

    generated_ids = outputs.sequences[0, input_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    verbalized_confidence = _parse_confidence(generated_text)
    predicted_label = _parse_answer(generated_text)

    # Log-prob for every generated token
    log_probs = []
    for i, score in enumerate(outputs.scores):
        log_prob_dist = torch.log_softmax(score[0], dim=-1)
        log_probs.append(log_prob_dist[generated_ids[i]].item())

    lnll = sum(log_probs) / len(log_probs) if log_probs else float("nan")

    # Trimmed LNLL: start from the first answer-letter token (A/B/C/D),
    # skipping the boilerplate prefix ("The correct answer is:").
    ans_token_ids = set(_answer_token_ids(tokenizer).values())
    start_idx = next(
        (i for i, tok_id in enumerate(generated_ids.tolist()) if tok_id in ans_token_ids),
        None,
    )
    if start_idx is not None and len(log_probs[start_idx:]) > 0:
        lnll_trimmed = sum(log_probs[start_idx:]) / len(log_probs[start_idx:])
    else:
        lnll_trimmed = float("nan")

    # Option 2 / paper-equivalent: log P of just the answer letter token,
    # read from the verbalized generation context (not a clean prompt).
    answer_token_logprob = log_probs[start_idx] if start_idx is not None else float("nan")

    return predicted_label, verbalized_confidence, lnll, lnll_trimmed, answer_token_logprob, generated_text


def get_all_signals(model, tokenizer, sample):
    predicted_label_tp, token_prob = get_token_probability(model, tokenizer, sample)
    torch.mps.empty_cache()

    predicted_label_vc, verbalized_conf, lnll, lnll_trimmed, answer_token_logprob, generated_text = (
        get_verbalized_and_lnll(model, tokenizer, sample)
    )
    torch.mps.empty_cache()

    predicted_label = predicted_label_vc or predicted_label_tp

    return {
        "predicted_label": predicted_label,
        "token_probability": token_prob,
        "verbalized_confidence": verbalized_conf,
        "lnll": lnll,
        "lnll_trimmed": lnll_trimmed,
        "answer_token_logprob": answer_token_logprob,
        "generated_text": generated_text,
    }


def _parse_confidence(text):
    match = re.search(r"confidence level is:\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if match:
        val = float(match.group(1))
        return min(max(val, 0.0), 100.0)
    return None


def _parse_answer(text):
    match = re.search(r"correct answer is:\s*([A-D])", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    # Fallback: first standalone letter A-D in text
    match = re.search(r"\b([A-D])\b", text)
    return match.group(1).upper() if match else None
