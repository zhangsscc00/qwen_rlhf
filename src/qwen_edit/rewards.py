from __future__ import annotations

from .eval import extract_updated, is_python_syntax_ok
from .patching import changed_line_count


def reward_patch_format(completions, **kwargs):
    scores = []
    for text in completions:
        scores.append(1.0 if extract_updated(text) is not None else 0.0)
    return scores


def reward_apply_exact(completions, before_code, after_code, **kwargs):
    scores = []
    for text, old_code, new_code in zip(completions, before_code, after_code):
        updated = extract_updated(text)
        if updated is None:
            scores.append(0.0)
            continue
        scores.append(1.0 if updated == new_code else 0.0)
    return scores


def reward_syntax(completions, before_code, **kwargs):
    scores = []
    for text, _old_code in zip(completions, before_code):
        updated = extract_updated(text)
        if updated is None:
            scores.append(0.0)
            continue
        scores.append(1.0 if is_python_syntax_ok(updated) else 0.0)
    return scores


def reward_minimality(completions, before_code, after_code, **kwargs):
    scores = []
    for text, old_code, new_code in zip(completions, before_code, after_code):
        updated = extract_updated(text)
        if updated is None:
            scores.append(0.0)
            continue
        gold_delta = max(1, changed_line_count(old_code, new_code))
        pred_delta = changed_line_count(old_code, updated)
        scores.append(max(0.0, 1.0 - abs(pred_delta - gold_delta) / gold_delta))
    return scores
