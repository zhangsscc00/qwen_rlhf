from __future__ import annotations

import ast
from statistics import mean

from .patching import apply_hunks, changed_line_count, parse_patch


def is_python_syntax_ok(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def score_prediction(sample: dict, prediction: str) -> dict:
    _, hunks = parse_patch(prediction)
    parse_ok = bool(hunks)
    if not parse_ok:
        return {
            "parse_ok": 0.0,
            "apply_ok": 0.0,
            "exact_match": 0.0,
            "syntax_ok": 0.0,
            "minimality": 0.0,
        }

    applied, apply_ok, _ = apply_hunks(sample["before_code"], hunks)
    exact = float(apply_ok and applied == sample["after_code"])
    syntax_ok = float(is_python_syntax_ok(applied)) if apply_ok else 0.0

    gold_delta = max(1, changed_line_count(sample["before_code"], sample["after_code"]))
    pred_delta = changed_line_count(sample["before_code"], applied) if apply_ok else gold_delta * 10
    minimality = max(0.0, 1.0 - abs(pred_delta - gold_delta) / gold_delta)

    return {
        "parse_ok": 1.0,
        "apply_ok": float(apply_ok),
        "exact_match": exact,
        "syntax_ok": syntax_ok,
        "minimality": minimality,
    }


def summarize_scores(rows: list[dict]) -> dict:
    keys = rows[0].keys() if rows else []
    return {key: mean(row[key] for row in rows) for key in keys}
