from __future__ import annotations

import argparse
import os
from pathlib import Path

import requests
from modelscope.hub.file_download import parallel_download


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--url', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--temp-subdir', default='.parallel_parts')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        print(f'already exists: {output}')
        return
    head = requests.head(args.url, allow_redirects=True, timeout=60)
    head.raise_for_status()
    file_size = int(head.headers['Content-Length'])
    temp_dir = output.parent / args.temp_subdir
    temp_dir.mkdir(parents=True, exist_ok=True)
    parallel_download(
        url=args.url,
        local_dir=str(temp_dir),
        file_name=output.name,
        cookies=None,
        file_size=file_size,
        disable_tqdm=False,
    )
    downloaded = temp_dir / output.name
    if not downloaded.exists():
        raise FileNotFoundError(downloaded)
    os.replace(downloaded, output)
    print(f'completed: {output}')


if __name__ == '__main__':
    main()
