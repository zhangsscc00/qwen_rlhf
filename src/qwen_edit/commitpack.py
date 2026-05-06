from __future__ import annotations

import json
from typing import Iterable

import requests


HF_COMMITPACK_URL = "https://huggingface.co/datasets/bigcode/commitpackft/resolve/main/data/{language}/data.jsonl"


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
    yield from iter_jsonl_url(HF_COMMITPACK_URL.format(language=language))
