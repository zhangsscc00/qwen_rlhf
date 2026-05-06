from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qwen_edit.eval import score_prediction, summarize_scores
from qwen_edit.utils import iter_jsonl


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--predictions", required=True, help="jsonl with fields: id, prediction")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = {row["id"]: row for row in iter_jsonl(args.dataset)}
    preds = {row["id"]: row["prediction"] for row in iter_jsonl(args.predictions)}
    scores = []
    for sample_id, sample in samples.items():
        if sample_id not in preds:
            continue
        scores.append(score_prediction(sample, preds[sample_id]))
    print(json.dumps(summarize_scores(scores), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
