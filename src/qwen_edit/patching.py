from __future__ import annotations

import difflib
import re
from dataclasses import dataclass


PATCH_HEADER_RE = re.compile(r"^###\s*FILE:\s*(.+)$", re.MULTILINE)
PATCH_BLOCK_RE = re.compile(
    r"<<< SEARCH\n(.*?)\n===\n(.*?)\n>>> REPLACE",
    re.DOTALL,
)


@dataclass
class PatchHunk:
    search: str
    replace: str


def make_hunks(
    old_text: str,
    new_text: str,
    *,
    context_lines: int = 3,
    max_hunks: int | None = None,
) -> list[PatchHunk]:
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    groups = matcher.get_grouped_opcodes(n=context_lines)

    hunks: list[PatchHunk] = []
    for group in groups:
        i1 = min(op[1] for op in group)
        i2 = max(op[2] for op in group)
        j1 = min(op[3] for op in group)
        j2 = max(op[4] for op in group)
        search = "".join(old_lines[i1:i2])
        replace = "".join(new_lines[j1:j2])
        if search == replace:
            continue
        hunks.append(PatchHunk(search=search, replace=replace))

    if max_hunks is not None and len(hunks) > max_hunks:
        raise ValueError(f"too many hunks: {len(hunks)} > {max_hunks}")
    return hunks


def format_patch(file_path: str, hunks: list[PatchHunk]) -> str:
    parts = [f"### FILE: {file_path}"]
    for hunk in hunks:
        parts.append(
            "<<< SEARCH\n"
            f"{hunk.search}"
            "===\n"
            f"{hunk.replace}"
            ">>> REPLACE"
        )
    return "\n".join(parts).strip() + "\n"


def parse_patch(text: str) -> tuple[str | None, list[PatchHunk]]:
    header = PATCH_HEADER_RE.search(text)
    file_path = header.group(1).strip() if header else None
    hunks = [PatchHunk(search=a, replace=b) for a, b in PATCH_BLOCK_RE.findall(text)]
    return file_path, hunks


def apply_hunks(original: str, hunks: list[PatchHunk]) -> tuple[str, bool, str]:
    updated = original
    for idx, hunk in enumerate(hunks):
        occurrences = updated.count(hunk.search)
        if occurrences != 1:
            return updated, False, f"hunk_{idx}_search_occurrences={occurrences}"
        updated = updated.replace(hunk.search, hunk.replace, 1)
    return updated, True, "ok"


def changed_line_count(old_text: str, new_text: str) -> int:
    diff = difflib.unified_diff(
        old_text.splitlines(),
        new_text.splitlines(),
        lineterm="",
    )
    count = 0
    for line in diff:
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+") or line.startswith("-"):
            count += 1
    return count
