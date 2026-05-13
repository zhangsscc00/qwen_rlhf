from __future__ import annotations

from typing import Any


SYSTEM_PROMPT = (
    "You are a coding assistant specialized in merging code updates."
)


def _block_text(text: str) -> str:
    return text if text.endswith("\n") else text + "\n"


def render_user_prompt(sample: dict[str, Any]) -> str:
    language = sample.get("language", "python")
    source_value = sample.get("source")
    if source_value in {"commitpackft", "instructcoder"}:
        source_value = sample.get("before_code", "")
    source = _block_text(source_value if source_value is not None else sample.get("before_code", ""))
    patch = _block_text(sample.get("input_patch", sample.get("target_patch", "")))
    return (
        "Please apply patch to source below.\n\n"
        "Source Code\n"
        f"~~~{language}\n"
        f"{source}"
        "~~~\n\n"
        "Update Patch\n"
        f"~~~{language}\n"
        f"{patch}"
        "~~~\n\n"
        "If conflicts or ambiguities arise, resolve them intelligently. "
        "Output your final result within <updated> tags."
    )


def render_target(sample: dict[str, Any]) -> str:
    updated = sample.get("target_updated", sample.get("after_code", ""))
    return f"<updated>\n{updated}</updated>"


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
    answer = render_target(sample) + (tokenizer.eos_token or "")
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
