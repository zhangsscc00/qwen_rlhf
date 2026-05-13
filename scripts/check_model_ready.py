from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir)
    index_path = model_dir / 'model.safetensors.index.json'
    if not index_path.exists():
        raise FileNotFoundError(index_path)

    index = json.loads(index_path.read_text(encoding='utf-8'))
    shards = sorted(set(index['weight_map'].values()))
    missing = [shard for shard in shards if not (model_dir / shard).exists()]
    expected_tensor_bytes = int(index['metadata']['total_size'])
    existing_shard_bytes = sum((model_dir / shard).stat().st_size for shard in shards if (model_dir / shard).exists())

    print(f'model_dir={model_dir}')
    print(f'expected_shards={len(shards)}')
    print(f'missing_shards={len(missing)}')
    for shard in missing:
        print(f'missing: {shard}')
    print(f'expected_tensor_bytes={expected_tensor_bytes}')
    print(f'existing_shard_bytes={existing_shard_bytes}')
    print('note=safetensors shard files are typically slightly larger than tensor bytes because of metadata/header overhead')
    print(f'ready={not missing}')


if __name__ == '__main__':
    main()
