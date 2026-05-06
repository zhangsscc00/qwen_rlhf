from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tqdm import tqdm

from qwen_edit.commitpack import stream_commitpack
from qwen_edit.dataset_builder import (
    build_commitpack_record,
    build_instructcoder_record,
    filter_commitpack_sample,
)
from qwen_edit.instructcoder import iter_instructcoder
from qwen_edit.utils import append_jsonl, ensure_parent, read_yaml, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dataset_semisynth.yaml")
    parser.add_argument("--max-examples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    cfg = read_yaml(args.config)

    train_path = ensure_parent(cfg["output"]["train_path"])
    valid_path = ensure_parent(cfg["output"]["valid_path"])
    train_path.write_text("", encoding="utf-8")
    valid_path.write_text("", encoding="utf-8")

    stats = Counter()
    target = args.max_examples or cfg["commitpack"]["max_examples"]

    pbar = tqdm(total=target, desc="build_semisynth")

    if cfg["commitpack"]["enabled"]:
        for sample in stream_commitpack(cfg["language"]):
            ok, reason = filter_commitpack_sample(sample, cfg)
            if not ok:
                stats[f"reject_{reason}"] += 1
                continue

            record = build_commitpack_record(sample, cfg)
            if record is None:
                stats["reject_patch_build"] += 1
                continue

            out_path = train_path if record["split"] == "train" else valid_path
            append_jsonl(out_path, record)
            stats[f"keep_{record['split']}"] += 1
            pbar.update(1)
            if stats["keep_train"] + stats["keep_valid"] >= target:
                break

    if (
        cfg.get("instructcoder", {}).get("enabled")
        and stats["keep_train"] + stats["keep_valid"] < target
    ):
        max_ic = min(
            cfg["instructcoder"]["max_examples"],
            target - (stats["keep_train"] + stats["keep_valid"]),
        )
        for idx, sample in enumerate(iter_instructcoder(split="valid")):
            record = build_instructcoder_record(sample, cfg, idx)
            if record is None:
                stats["reject_instructcoder"] += 1
                continue
            out_path = train_path if record["split"] == "train" else valid_path
            append_jsonl(out_path, record)
            stats[f"keep_{record['split']}"] += 1
            pbar.update(1)
            if max_ic <= 0:
                break
            max_ic -= 1
            if stats["keep_train"] + stats["keep_valid"] >= target:
                break

    pbar.close()
    stats["total_kept"] = stats["keep_train"] + stats["keep_valid"]
    stats_path = ensure_parent(cfg["output"]["stats_path"])
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("done: %s", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
