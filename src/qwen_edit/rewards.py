from __future__ import annotations

from .eval import is_python_syntax_ok
from .patching import apply_hunks, changed_line_count, parse_patch


def reward_patch_format(completions, **kwargs):
    scores = []
    for text in completions:
        _, hunks = parse_patch(text)
        scores.append(1.0 if hunks else 0.0)
    return scores


def reward_apply_exact(completions, before_code, after_code, **kwargs):
    scores = []
    for text, old_code, new_code in zip(completions, before_code, after_code):
        _, hunks = parse_patch(text)
        if not hunks:
            scores.append(0.0)
            continue
        applied, ok, _ = apply_hunks(old_code, hunks)
        scores.append(1.0 if ok and applied == new_code else 0.0)
    return scores


def reward_syntax(completions, before_code, **kwargs):
    scores = []
    for text, old_code in zip(completions, before_code):
        _, hunks = parse_patch(text)
        if not hunks:
            scores.append(0.0)
            continue
        applied, ok, _ = apply_hunks(old_code, hunks)
        scores.append(1.0 if ok and is_python_syntax_ok(applied) else 0.0)
    return scores


def reward_minimality(completions, before_code, after_code, **kwargs):
    scores = []
    for text, old_code, new_code in zip(completions, before_code, after_code):
        _, hunks = parse_patch(text)
        if not hunks:
            scores.append(0.0)
            continue
        applied, ok, _ = apply_hunks(old_code, hunks)
        if not ok:
            scores.append(0.0)
            continue
        gold_delta = max(1, changed_line_count(old_code, new_code))
        pred_delta = changed_line_count(old_code, applied)
        scores.append(max(0.0, 1.0 - abs(pred_delta - gold_delta) / gold_delta))
    return scores
