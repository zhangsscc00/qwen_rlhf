from __future__ import annotations

from typing import Any


SYSTEM_PROMPT = (
    "You are a precise code editing model. "
    "Given an edit request and the current file, return only SEARCH/REPLACE diff hunks. "
    "Do not explain your answer."
)


def render_user_prompt(sample: dict[str, Any]) -> str:
    return (
        f"Instruction:\n{sample['instruction']}\n\n"
        f"Language: {sample['language']}\n"
        f"File: {sample['file_path']}\n\n"
        "Current file content:\n"
        "```python\n"
        f"{sample['before_code']}\n"
        "```\n\n"
        "Return only SEARCH/REPLACE hunks for this file."
    )


def tokenize_sample(tokenizer, sample: dict[str, Any], max_length: int) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_user_prompt(sample)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    answer = sample["target_patch"] + (tokenizer.eos_token or "")
    full_text = prompt + answer

    full = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )
    prompt_ids = tokenizer(
        prompt,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )["input_ids"]

    labels = list(full["input_ids"])
    prompt_len = min(len(prompt_ids), len(labels))
    labels[:prompt_len] = [-100] * prompt_len

    full["labels"] = labels
    return full
