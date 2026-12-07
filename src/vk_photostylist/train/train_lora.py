import hashlib
import json
import subprocess
from pathlib import Path

import hydra
import mlflow
import torch
from omegaconf import DictConfig, OmegaConf
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

from vk_photostylist.data.download import ensure_dataset
from vk_photostylist.infer.prompts import build_system_prompt
from vk_photostylist.infer.styles import get_style_values
from vk_photostylist.train.plots import save_training_curves

ROOT = Path(__file__).resolve().parents[3]
IGNORE_LABEL_ID = -100


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]

    allowed = get_style_values()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"Invalid text in row {index}")
        if row.get("style") not in allowed:
            raise ValueError(f"Invalid style in row {index}: {row.get('style')}")

    return rows


def split_rows(
    rows: list[dict],
    seed: int,
    test_size: float = 0.30,
    val_test_ratio: float = 0.50,
) -> dict[str, list[int]]:
    indices = list(range(len(rows)))
    labels = [row["style"] for row in rows]

    train, holdout = train_test_split(
        indices,
        test_size=test_size,
        stratify=labels,
        random_state=seed,
    )
    validation, test = train_test_split(
        holdout,
        test_size=val_test_ratio,
        stratify=[labels[idx] for idx in holdout],
        random_state=seed,
    )
    return {"train": train, "validation": validation, "test": test}


def encode_row(row: dict, tokenizer, system_prompt: str) -> dict:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": row["text"].strip()},
    ]
    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )

    answer = json.dumps({"style": row["style"]})
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    answer_ids.append(tokenizer.eos_token_id)

    input_ids = prompt_ids + answer_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_LABEL_ID] * len(prompt_ids) + answer_ids,
    }


def _flatten_config(cfg: DictConfig) -> dict[str, str]:
    flat: dict[str, str] = {}
    container = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(container, dict):
        return flat
    for section, value in container.items():
        if isinstance(value, dict):
            for key, inner in value.items():
                flat[f"{section}.{key}"] = str(inner)
        else:
            flat[section] = str(value)
    return flat


def run_training(cfg: DictConfig) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16")

    set_seed(cfg.seed)
    data_path = ensure_dataset(ROOT / cfg.data.path, repo_root=ROOT)
    output = ROOT / cfg.train.output
    output.mkdir(parents=True, exist_ok=True)

    rows = read_rows(data_path)
    splits = split_rows(
        rows,
        seed=cfg.seed,
        test_size=cfg.data.test_size,
        val_test_ratio=cfg.data.val_test_ratio,
    )
    split_path = output / "splits.json"
    split_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    system_prompt = build_system_prompt()
    prompt_path = output / "system_prompt.txt"
    prompt_path.write_text(system_prompt, encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    tokenizer.padding_side = "right"

    train_data = [
        encode_row(rows[idx], tokenizer, system_prompt) for idx in splits["train"]
    ]
    validation_data = [
        encode_row(rows[idx], tokenizer, system_prompt) for idx in splits["validation"]
    ]

    for name, indices in splits.items():
        print(f"{name}: {len(indices)}")
    print(f"Max train tokens: {max(len(row['input_ids']) for row in train_data)}")

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        dtype=torch.bfloat16,
        attn_implementation=cfg.model.attn_implementation,
    )
    model.config.use_cache = False

    target_modules = list(cfg.model.lora_target_modules)
    adapter_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.model.lora_rank,
        lora_alpha=cfg.model.lora_alpha,
        lora_dropout=cfg.model.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, adapter_config)
    model.print_trainable_parameters()

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=cfg.train.pad_to_multiple_of,
        label_pad_token_id=IGNORE_LABEL_ID,
    )

    short_run = cfg.train.max_steps > 0
    args = TrainingArguments(
        output_dir=str(output / "checkpoints"),
        num_train_epochs=cfg.train.epochs,
        max_steps=cfg.train.max_steps,
        per_device_train_batch_size=cfg.train.batch_size,
        per_device_eval_batch_size=cfg.train.eval_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation,
        learning_rate=cfg.train.learning_rate,
        weight_decay=float(cfg.train.weight_decay),
        warmup_steps=(
            cfg.train.short_run_warmup_steps if short_run else cfg.train.warmup_steps
        ),
        lr_scheduler_type=cfg.train.lr_scheduler_type,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="no" if short_run else "epoch",
        prediction_loss_only=True,
        save_strategy="no",
        logging_steps=1 if short_run else cfg.train.logging_steps,
        report_to="none",
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=collator,
    )

    mlflow.set_tracking_uri(cfg.logging.tracking_uri)
    mlflow.set_experiment(cfg.logging.experiment_name)
    with mlflow.start_run(run_name=output.name):
        mlflow.log_params(_flatten_config(cfg))
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        mlflow.set_tag("git_commit", commit)
        mlflow.set_tag(
            "data_sha256", hashlib.sha256(data_path.read_bytes()).hexdigest()
        )
        mlflow.log_artifact(str(split_path))
        mlflow.log_artifact(str(prompt_path))

        torch.cuda.reset_peak_memory_stats()
        result = trainer.train()
        peak_gib = torch.cuda.max_memory_allocated() / 1024**3

        for entry in trainer.state.log_history:
            metrics = {
                key: value
                for key, value in entry.items()
                if key != "step" and isinstance(value, (int, float))
            }
            if metrics:
                mlflow.log_metrics(metrics, step=int(entry.get("step", 0)))

        mlflow.log_metric("peak_gpu_gib", peak_gib)
        trainer.save_metrics("train", result.metrics)
        trainer.save_state()

        plots_dir = ROOT / cfg.logging.plots_dir
        for plot_path in save_training_curves(
            trainer.state.log_history, plots_dir, output.name
        ):
            mlflow.log_artifact(str(plot_path))

        adapter_path = output / "adapter"
        model.save_pretrained(adapter_path)
        tokenizer.save_pretrained(adapter_path)

        print(f"Adapter: {adapter_path}")
        print(f"Peak PyTorch GPU memory: {peak_gib:.2f} GiB")
        print(f"Training time: {result.metrics['train_runtime']:.1f} seconds")
        return adapter_path


@hydra.main(version_base="1.3", config_path="../../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_training(cfg)


if __name__ == "__main__":
    main()
