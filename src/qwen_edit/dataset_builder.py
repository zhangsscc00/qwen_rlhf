from __future__ import annotations

import ast
import hashlib
import re
from typing import Any

from .instructions import synthesize_instruction
from .patching import apply_hunks, changed_line_count, format_patch, hunks_to_changes, make_hunks, parse_patch


SECRET_LIKE_PATTERNS = [
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\baws_access_key_id\b", re.IGNORECASE),
    re.compile(r"\baws_secret_access_key\b", re.IGNORECASE),
    re.compile(r"\bAWS_ACCESS_KEY_ID\b"),
    re.compile(r"\bAWS_SECRET_ACCESS_KEY\b"),
]


def _lower(x: Any) -> str:
    return str(x or "").strip().lower()


def _looks_secret_like(text: str) -> bool:
    return any(pattern.search(text) for pattern in SECRET_LIKE_PATTERNS)


def stable_split(key: str, train_ratio: float) -> str:
    score = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 10_000
    return "train" if score < int(train_ratio * 10_000) else "valid"


def filter_commitpack_sample(sample: dict, cfg: dict) -> tuple[bool, str]:
    filters = cfg["filters"]
    subject = str(sample.get("subject") or "")

    old_code = str(sample.get("old_contents") or "")
    new_code = str(sample.get("new_contents") or "")
    old_file = str(sample.get("old_file") or "")
    new_file = str(sample.get("new_file") or "")
    license_name = _lower(sample.get("license"))

    if filters["require_same_path"] and old_file != new_file:
        return False, "rename_or_path_change"
    if not old_file.endswith(".py"):
        return False, "non_python_file"
    if not (filters["min_old_chars"] <= len(old_code) <= filters["max_old_chars"]):
        return False, "old_size"
    if not (filters["min_new_chars"] <= len(new_code) <= filters["max_new_chars"]):
        return False, "new_size"
    if "\x00" in old_code or "\x00" in new_code:
        return False, "binary_like"
    if _looks_secret_like(old_code) or _looks_secret_like(new_code):
        return False, "secret_like"
    if not (_is_python(old_code) and _is_python(new_code)):
        return False, "syntax"

    allowed = {_lower(x) for x in cfg["commitpack"]["allowed_licenses"]}
    if allowed and license_name and license_name not in allowed:
        return False, "license"

    for pattern in filters["reject_subject_patterns"]:
        if re.search(pattern, subject, re.IGNORECASE):
            return False, "subject_pattern"

    changed = changed_line_count(old_code, new_code)
    if changed < filters["min_changed_lines"] or changed > filters["max_changed_lines"]:
        return False, "changed_lines"

    return True, "ok"


def build_commitpack_record(sample: dict, cfg: dict) -> dict | None:
    ok, _ = filter_commitpack_sample(sample, cfg)
    if not ok:
        return None

    file_path = str(sample["new_file"])
    old_code = str(sample["old_contents"])
    new_code = str(sample["new_contents"])
    filters = cfg["filters"]

    try:
        hunks = make_hunks(
            old_code,
            new_code,
            context_lines=filters["context_lines"],
            max_hunks=filters["max_hunks"],
        )
    except ValueError:
        return None

    if not hunks:
        return None

    patch = format_patch(file_path, hunks)
    changes = hunks_to_changes(hunks)
    applied, success, reason = apply_hunks(old_code, hunks)
    if not success or applied != new_code:
        return None
    _, parsed_hunks = parse_patch(patch)
    parsed_applied, parsed_success, _ = apply_hunks(old_code, parsed_hunks)
    if not parsed_success or parsed_applied != new_code:
        return None

    changed = changed_line_count(old_code, new_code)
    instruction = synthesize_instruction(
        file_path=file_path,
        subject=str(sample.get("subject") or ""),
        message=str(sample.get("message") or ""),
        changed_lines=changed,
        num_hunks=len(hunks),
    )

    key = f"{sample.get('commit','unknown')}::{file_path}"
    split = stable_split(key, cfg["split"]["train_ratio"])
    return {
        "id": key,
        "split": split,
        "source": old_code,
        "dataset_source": "commitpackft",
        "language": "python",
        "file_path": file_path,
        "instruction": instruction,
        "before_code": old_code,
        "after_code": new_code,
        "input_patch": patch,
        "changes": changes,
        "target_updated": new_code,
        "target_patch": patch,
        "metadata": {
            "commit": sample.get("commit"),
            "subject": sample.get("subject"),
            "message": sample.get("message"),
            "license": sample.get("license"),
            "changed_lines": changed,
            "num_hunks": len(hunks),
            "apply_check": reason,
        },
    }


def _is_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def build_instructcoder_record(sample: dict, cfg: dict, index: int) -> dict | None:
    before_code = str(sample.get("input") or "")
    after_code = str(sample.get("output") or "")
    instruction = str(sample.get("instruction") or "").strip()
    if not before_code or not after_code or not instruction:
        return None
    if len(before_code) > cfg["filters"]["max_old_chars"] or len(after_code) > cfg["filters"]["max_new_chars"]:
        return None
    if not (_is_python(before_code) and _is_python(after_code)):
        return None

    changed = changed_line_count(before_code, after_code)
    if changed < cfg["filters"]["min_changed_lines"] or changed > cfg["filters"]["max_changed_lines"]:
        return None

    try:
        hunks = make_hunks(
            before_code,
            after_code,
            context_lines=cfg["filters"]["context_lines"],
            max_hunks=cfg["filters"]["max_hunks"],
        )
    except ValueError:
        return None

    if not hunks:
        return None

    patch = format_patch("instructcoder_sample.py", hunks)
    changes = hunks_to_changes(hunks)
    applied, success, _ = apply_hunks(before_code, hunks)
    if not success or applied != after_code:
        return None
    _, parsed_hunks = parse_patch(patch)
    parsed_applied, parsed_success, _ = apply_hunks(before_code, parsed_hunks)
    if not parsed_success or parsed_applied != after_code:
        return None

    key = f"instructcoder::{index}"
    split = stable_split(key, cfg["split"]["train_ratio"])
    return {
        "id": key,
        "split": split,
        "source": before_code,
        "dataset_source": "instructcoder",
        "language": "python",
        "file_path": "instructcoder_sample.py",
        "instruction": instruction.rstrip(".") + ". Apply the provided update patch. Do not add explanations.",
        "before_code": before_code,
        "after_code": after_code,
        "input_patch": patch,
        "changes": changes,
        "target_updated": after_code,
        "target_patch": patch,
        "metadata": {
            "changed_lines": changed,
            "num_hunks": len(hunks),
        },
    }
