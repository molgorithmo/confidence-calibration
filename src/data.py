from datasets import load_dataset, concatenate_datasets

MEDICAL_SUBJECTS = [
    "clinical_knowledge",
    "medical_genetics",
    "anatomy",
    "professional_medicine",
    "college_medicine",
    "college_biology",
]

ANSWER_LABELS = ["A", "B", "C", "D"]


def load_mmlu_medical(split="test", subjects=None):
    if subjects is None:
        subjects = MEDICAL_SUBJECTS

    splits = []
    for subject in subjects:
        ds = load_dataset("cais/mmlu", subject, split=split)
        if "subject" not in ds.column_names:
            ds = ds.add_column("subject", [subject] * len(ds))
        splits.append(ds)

    return concatenate_datasets(splits)


def format_question(sample):
    choices = "\n".join(
        f"{label}) {choice}"
        for label, choice in zip(ANSWER_LABELS, sample["choices"])
    )
    return f"{sample['question']}\n{choices}"


def get_correct_label(sample):
    return ANSWER_LABELS[sample["answer"]]
