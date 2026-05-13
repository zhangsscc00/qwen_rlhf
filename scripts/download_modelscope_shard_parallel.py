from __future__ import annotations

import argparse
import os
from pathlib import Path

import requests
from modelscope.hub.file_download import parallel_download


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--file-path', required=True)
    parser.add_argument('--target-dir', required=True)
    parser.add_argument('--revision', default='master')
    parser.add_argument('--temp-subdir', default='.parallel_parts')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_dir = Path(args.target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / Path(args.file_path).name
    if final_path.exists():
        print(f'already exists: {final_path}')
        return

    meta_url = (
        f'https://modelscope.cn/api/v1/models/{args.model_id}/repo'
        f'?Revision={args.revision}&FilePath={args.file_path}'
    )
    meta = requests.get(
        meta_url,
        headers={'Range': 'bytes=0-0'},
        allow_redirects=False,
        timeout=60,
    )
    meta.raise_for_status()
    signed_url = meta.headers['Location']

    head = requests.head(signed_url, allow_redirects=True, timeout=60)
    head.raise_for_status()
    file_size = int(head.headers['Content-Length'])

    temp_dir = target_dir / args.temp_subdir
    temp_dir.mkdir(parents=True, exist_ok=True)
    parallel_download(
        url=signed_url,
        local_dir=str(temp_dir),
        file_name=Path(args.file_path).name,
        cookies=None,
        file_size=file_size,
        disable_tqdm=False,
    )

    downloaded = temp_dir / Path(args.file_path).name
    if not downloaded.exists():
        raise FileNotFoundError(downloaded)
    os.replace(downloaded, final_path)
    print(f'completed: {final_path}')


if __name__ == '__main__':
    main()
