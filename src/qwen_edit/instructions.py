from __future__ import annotations

import os
import re


def _normalize_message(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _looks_bad_subject(subject: str) -> bool:
    subject = subject.lower().strip()
    return not subject or subject.startswith(("merge", "revert", "release", "bump"))


def synthesize_instruction(
    *,
    file_path: str,
    subject: str,
    message: str,
    changed_lines: int,
    num_hunks: int,
) -> str:
    base = os.path.basename(file_path)
    subject = _normalize_message(subject)
    message = _normalize_message(message)

    if not _looks_bad_subject(subject):
        action = subject.rstrip(".")
        if not action[0].isupper():
            action = action[0].upper() + action[1:]
    elif message:
        action = message.split(".")[0].rstrip(".")
        if action and not action[0].isupper():
            action = action[0].upper() + action[1:]
    else:
        action = f"Update {base}"

    scope_hint = "Keep the change localized." if changed_lines <= 20 else "Preserve unrelated code."
    hunk_hint = (
        "Return a single focused SEARCH/REPLACE hunk."
        if num_hunks == 1
        else f"Return {num_hunks} SEARCH/REPLACE hunks only."
    )
    return (
        f"Edit `{base}`: {action}. "
        f"{scope_hint} {hunk_hint} Do not add explanations."
    )
