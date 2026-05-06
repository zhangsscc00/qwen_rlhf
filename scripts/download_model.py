from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import requests
from huggingface_hub import snapshot_download as hf_snapshot_download
from modelscope import snapshot_download as ms_snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--source", choices=["auto", "hf", "modelscope"], default="auto")
    parser.add_argument("--revision", default="master")
    parser.add_argument("--chunk-mb", type=int, default=0, help="If >0, only download one chunk per missing file.")
    return parser.parse_args()


def _download_modelscope_file(
    *,
    model_id: str,
    revision: str,
    file_path: str,
    target_dir: Path,
    chunk_mb: int = 0,
    chunk_size: int = 8 * 1024 * 1024,
) -> Path:
    target_path = target_dir / file_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        logging.info("already exists: %s", target_path)
        return target_path

    temp_dir = target_dir / "._____temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / Path(file_path).name

    meta_url = (
        f"https://modelscope.cn/api/v1/models/{model_id}/repo"
        f"?Revision={revision}&FilePath={file_path}"
    )
    meta = requests.get(
        meta_url,
        headers={"Range": "bytes=0-0"},
        allow_redirects=False,
        timeout=60,
    )
    meta.raise_for_status()
    location = meta.headers.get("Location")
    if not location:
        raise RuntimeError(f"no redirect location for {file_path}")

    head = requests.head(location, allow_redirects=True, timeout=60)
    head.raise_for_status()
    total_size = int(head.headers["Content-Length"])
    downloaded = temp_path.stat().st_size if temp_path.exists() else 0
    chunk_limit = chunk_mb * 1024 * 1024 if chunk_mb > 0 else None

    logging.info(
        "downloading %s from %s/%s bytes",
        file_path,
        f"{downloaded:,}",
        f"{total_size:,}",
    )
    range_end = None
    if chunk_limit:
        range_end = min(downloaded + chunk_limit - 1, total_size - 1)
    if downloaded or range_end is not None:
        range_value = f"bytes={downloaded}-{'' if range_end is None else range_end}"
        headers = {"Range": range_value}
    else:
        headers = {}
    with requests.get(location, headers=headers, stream=True, timeout=60) as response:
        response.raise_for_status()
        mode = "ab" if downloaded else "wb"
        with temp_path.open(mode) as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if downloaded % (256 * 1024 * 1024) < chunk_size:
                    logging.info(
                        "%s progress: %.2f%%",
                        file_path,
                        downloaded / total_size * 100,
                    )

    current_size = temp_path.stat().st_size
    if current_size != total_size:
        if chunk_limit:
            logging.info("partial chunk complete for %s: %s/%s", file_path, current_size, total_size)
            return temp_path
        raise RuntimeError(f"incomplete download for {file_path}: {current_size} != {total_size}")
    os.replace(temp_path, target_path)
    logging.info("completed %s", target_path)
    return target_path


def _download_modelscope_model(args: argparse.Namespace, target: Path) -> None:
    index_path = target / "model.safetensors.index.json"
    if not index_path.exists():
        small_patterns = [
            "*.json",
            "*.txt",
            "README.md",
            "LICENSE",
            ".gitattributes",
        ]
        ms_snapshot_download(
            args.model_id,
            local_dir=str(target),
            allow_patterns=small_patterns,
            max_workers=4,
        )
    if not index_path.exists():
        raise FileNotFoundError(f"missing index file: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = sorted(set(index["weight_map"].values()))
    for shard in shards:
        _download_modelscope_file(
            model_id=args.model_id,
            revision=args.revision,
            file_path=shard,
            target_dir=target,
            chunk_mb=args.chunk_mb,
        )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    target = Path(args.target_dir)
    target.mkdir(parents=True, exist_ok=True)

    if args.source in {"auto", "modelscope"}:
        try:
            logging.info("trying ModelScope download: %s", args.model_id)
            _download_modelscope_model(args, target)
            logging.info("ModelScope download complete: %s", target)
            return
        except Exception as exc:
            logging.warning("ModelScope download failed: %s", exc)
            if args.source == "modelscope":
                raise

    logging.info("trying Hugging Face download: %s", args.model_id)
    path = hf_snapshot_download(
        repo_id=args.model_id,
        local_dir=str(target),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    logging.info("Hugging Face download complete: %s", path)


if __name__ == "__main__":
    main()
