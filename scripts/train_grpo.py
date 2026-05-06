from __future__ import annotations

import argparse
import locale
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

locale.getpreferredencoding = lambda do_setlocale=True: "utf-8"
if hasattr(locale, "getencoding"):
    locale.getencoding = lambda: "utf-8"
os.environ.setdefault("PYTHONUTF8", "1")

from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from qwen_edit.rewards import (
    reward_apply_exact,
    reward_minimality,
    reward_patch_format,
    reward_syntax,
)
from qwen_edit.sft_dataset import SYSTEM_PROMPT, render_user_prompt
from qwen_edit.utils import iter_jsonl, read_yaml, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/grpo.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    cfg = read_yaml(args.config)

    rows = list(iter_jsonl(cfg["train_file"]))
    dataset = Dataset.from_list(
        [
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": render_user_prompt(row)},
                ],
                "before_code": row["before_code"],
                "after_code": row["after_code"],
                "file_path": row["file_path"],
                "id": row["id"],
            }
            for row in rows
        ]
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"], trust_remote_code=True)

    training_args = GRPOConfig(
        output_dir=cfg["output_dir"],
        learning_rate=float(cfg["training"]["learning_rate"]),
        per_device_train_batch_size=int(cfg["training"]["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["training"]["gradient_accumulation_steps"]),
        logging_steps=int(cfg["training"]["logging_steps"]),
        save_steps=int(cfg["training"]["save_steps"]),
        num_train_epochs=float(cfg["training"]["num_train_epochs"]),
        num_generations=int(cfg["num_generations"]),
        max_prompt_length=int(cfg["max_prompt_length"]),
        max_completion_length=int(cfg["max_completion_length"]),
        report_to=[],
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            reward_patch_format,
            reward_apply_exact,
            reward_syntax,
            reward_minimality,
        ],
        args=training_args,
        train_dataset=dataset,
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])


if __name__ == "__main__":
    main()
