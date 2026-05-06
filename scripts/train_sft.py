from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from qwen_edit.sft_dataset import tokenize_sample
from qwen_edit.utils import iter_jsonl, read_yaml, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft_lora.yaml")
    return parser.parse_args()


def _maybe_bnb_config(cfg: dict):
    qcfg = cfg.get("quantization", {})
    if not qcfg.get("load_in_4bit", False):
        return None
    try:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=qcfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=getattr(torch, qcfg.get("bnb_4bit_compute_dtype", "bfloat16")),
            bnb_4bit_use_double_quant=qcfg.get("bnb_4bit_use_double_quant", True),
        )
    except Exception as exc:
        logging.warning("4bit disabled: %s", exc)
        return None


def load_jsonl_dataset(path: str) -> Dataset:
    return Dataset.from_list(list(iter_jsonl(path)))


def main() -> None:
    args = parse_args()
    setup_logging()
    cfg = read_yaml(args.config)

    train_rows = load_jsonl_dataset(cfg["train_file"])
    valid_rows = load_jsonl_dataset(cfg["valid_file"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_length = int(cfg["max_length"])
    train_ds = train_rows.map(lambda x: tokenize_sample(tokenizer, x, max_length))
    valid_ds = valid_rows.map(lambda x: tokenize_sample(tokenizer, x, max_length))
    columns = ["input_ids", "attention_mask", "labels"]
    train_ds.set_format(type="torch", columns=columns)
    valid_ds.set_format(type="torch", columns=columns)

    quantization_config = _maybe_bnb_config(cfg)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name_or_path"],
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        quantization_config=quantization_config,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False

    lora_cfg = cfg["lora"]
    peft_cfg = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    tcfg = cfg["training"]
    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tcfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
        warmup_ratio=float(tcfg["warmup_ratio"]),
        num_train_epochs=float(tcfg["num_train_epochs"]),
        logging_steps=int(tcfg["logging_steps"]),
        eval_strategy="steps",
        eval_steps=int(tcfg["eval_steps"]),
        save_steps=int(tcfg["save_steps"]),
        save_total_limit=int(tcfg["save_total_limit"]),
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        bf16=bool(tcfg["bf16"] and torch.cuda.is_available()),
        fp16=False,
        gradient_checkpointing=bool(tcfg["gradient_checkpointing"]),
        report_to=[],
        seed=int(cfg["seed"]),
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])


if __name__ == "__main__":
    main()
