from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from huggingface_hub import hf_hub_download
import requests


HF_COMMITPACK_URL = "https://huggingface.co/datasets/bigcode/commitpackft/resolve/main/data/{language}/data.jsonl"
HF_COMMITPACK_REPO = "bigcode/commitpackft"
DEFAULT_CACHE_DIR = Path("data/raw/hf_cache/commitpackft")


def iter_jsonl_url(url: str, timeout: int = 120) -> Iterable[dict]:
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            if isinstance(line, bytes):
                line = line.decode("utf-8")
            yield json.loads(line)


def stream_commitpack(language: str = "python") -> Iterable[dict]:
    try:
        local_path = hf_hub_download(
            repo_id=HF_COMMITPACK_REPO,
            repo_type="dataset",
            filename=f"data/{language}/data.jsonl",
            cache_dir=DEFAULT_CACHE_DIR,
        )
    except Exception:
        yield from iter_jsonl_url(HF_COMMITPACK_URL.format(language=language))
        return

    with Path(local_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
