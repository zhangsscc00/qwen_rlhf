from __future__ import annotations

import ast
import re
from statistics import mean

from .patching import changed_line_count


UPDATED_RE = re.compile(r"<updated>(.*?)</updated>", re.DOTALL)


def is_python_syntax_ok(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def extract_updated(text: str) -> str | None:
    match = UPDATED_RE.search(text or "")
    if not match:
        return None
    content = match.group(1)
    if content.startswith("\r\n"):
        content = content[2:]
    elif content.startswith("\n"):
        content = content[1:]
    return content


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def score_prediction(sample: dict, prediction: str) -> dict:
    updated = extract_updated(prediction)
    parse_ok = updated is not None
    if not parse_ok:
        return {
            "parse_ok": 0.0,
            "apply_ok": 0.0,
            "exact_match": 0.0,
            "syntax_ok": 0.0,
            "minimality": 0.0,
        }

    source_value = sample.get("source")
    if source_value in {"commitpackft", "instructcoder"}:
        source_value = sample.get("before_code")
    before_code = source_value if source_value is not None else sample["before_code"]
    after_code = sample.get("target_updated", sample["after_code"])
    updated_norm = _normalize_newlines(updated)
    after_norm = _normalize_newlines(after_code)
    exact = float(updated_norm == after_norm)
    syntax_ok = float(is_python_syntax_ok(updated_norm))

    gold_delta = max(1, changed_line_count(before_code, after_code))
    pred_delta = changed_line_count(before_code, updated_norm)
    minimality = max(0.0, 1.0 - abs(pred_delta - gold_delta) / gold_delta)

    return {
        "parse_ok": 1.0,
        "apply_ok": exact,
        "exact_match": exact,
        "syntax_ok": syntax_ok,
        "minimality": minimality,
    }


def summarize_scores(rows: list[dict]) -> dict:
    keys = rows[0].keys() if rows else []
    return {key: mean(row[key] for row in rows) for key in keys}
