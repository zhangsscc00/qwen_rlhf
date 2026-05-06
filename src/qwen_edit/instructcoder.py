from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from huggingface_hub import hf_hub_download


def iter_instructcoder(
    *,
    split: str = "train",
    local_dir: str = "data/raw/hf_cache/instructcoder",
) -> Iterable[dict]:
    filename = f"{split}.json"
    path = hf_hub_download(
        repo_id="likaixin/InstructCoder",
        filename=filename,
        repo_type="dataset",
        local_dir=local_dir,
        local_dir_use_symlinks=False,
    )
    with Path(path).open("r", encoding="utf-8") as f:
        rows = json.load(f)
    for row in rows:
        yield row
