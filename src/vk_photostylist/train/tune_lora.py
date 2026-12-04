import argparse
import gc
import json
from collections import defaultdict

import optuna
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from vk_photostylist.infer.prompts import build_system_prompt
from vk_photostylist.train.train_lora import ROOT, encode_row, read_rows, split_rows

TARGET_MODULE_PRESETS = {
    "qv": ["q_proj", "v_proj"],
    "qkvo": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


class _OptunaPruningCallback(TrainerCallback):
    def __init__(self, trial: optuna.Trial) -> None:
        self.trial = trial
        self.best_eval_loss = float("inf")

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or "eval_loss" not in metrics:
            return
        eval_loss = float(metrics["eval_loss"])
        self.best_eval_loss = min(self.best_eval_loss, eval_loss)
        self.trial.report(eval_loss, step=state.global_step)
        if self.trial.should_prune():
            raise optuna.TrialPruned()


def _stratified_subset(rows, indices, per_class: int, seed: int):
    by_style = defaultdict(list)
    for idx in indices:
        by_style[rows[idx]["style"]].append(idx)

    selected = []
    for style in sorted(by_style):
        selected.extend(by_style[style][:per_class])
    return selected


def run_study(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    data_rel: str = "src/data/raw/styles.jsonl",
    output_rel: str = "artifacts/optuna",
    n_trials: int = 6,
    max_steps: int = 50,
    eval_steps: int = 25,
    val_per_class: int = 20,
    seed: int = 42,
) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16")

    data_path = ROOT / data_rel
    output_dir = ROOT / output_rel
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(data_path)
    splits = split_rows(rows, seed)
    val_indices = _stratified_subset(
        rows, splits["validation"], per_class=val_per_class, seed=seed
    )

    system_prompt = build_system_prompt()
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    tokenizer.padding_side = "right"

    train_data = [
        encode_row(rows[i], tokenizer, system_prompt) for i in splits["train"]
    ]
    val_data = [encode_row(rows[i], tokenizer, system_prompt) for i in val_indices]

    print(
        f"Optuna HPO: {n_trials} trials, max_steps={max_steps}, "
        f"train={len(train_data)}, val_subset={len(val_data)}",
        flush=True,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    def objective(trial: optuna.Trial) -> float:
        set_seed(seed)

        learning_rate = trial.suggest_float("learning_rate", 5e-5, 5e-4, log=True)
        lora_rank = trial.suggest_categorical("lora_rank", [4, 8, 16, 32])
        lora_alpha_mult = trial.suggest_categorical("lora_alpha_mult", [1, 2])
        lora_alpha = lora_rank * lora_alpha_mult
        lora_dropout = trial.suggest_categorical("lora_dropout", [0.0, 0.05, 0.1])
        weight_decay = trial.suggest_categorical("weight_decay", [0.0, 0.01, 0.05])
        target_preset = trial.suggest_categorical("target_modules", ["qv", "qkvo"])
        target_modules = TARGET_MODULE_PRESETS[target_preset]

        model = None
        trainer = None
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
            )
            model.config.use_cache = False

            adapter_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none",
            )
            model = get_peft_model(model, adapter_config)

            args = TrainingArguments(
                output_dir=str(output_dir / f"trial_{trial.number}"),
                max_steps=max_steps,
                per_device_train_batch_size=2,
                per_device_eval_batch_size=4,
                gradient_accumulation_steps=8,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                warmup_steps=5,
                lr_scheduler_type="cosine",
                bf16=True,
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                eval_strategy="steps",
                eval_steps=eval_steps,
                prediction_loss_only=True,
                save_strategy="no",
                logging_steps=eval_steps,
                report_to="none",
                seed=seed,
            )

            prune_cb = _OptunaPruningCallback(trial)
            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=train_data,
                eval_dataset=val_data,
                data_collator=collator,
                callbacks=[prune_cb],
            )

            trainer.train()
            return prune_cb.best_eval_loss
        finally:
            del trainer
            del model
            gc.collect()
            torch.cuda.empty_cache()

    storage = f"sqlite:///{(output_dir / 'study.db').resolve()}"
    study = optuna.create_study(
        study_name="qwen25-15b-styles-lora",
        storage=storage,
        load_if_exists=False,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=0),
    )

    # Enqueue v2 baseline config as Trial 0 for a direct apples-to-apples reference
    study.enqueue_trial(
        {
            "learning_rate": 2e-4,
            "lora_rank": 8,
            "lora_alpha_mult": 2,
            "lora_dropout": 0.05,
            "weight_decay": 0.0,
            "target_modules": "qv",
        }
    )

    study.optimize(objective, n_trials=n_trials)

    best = study.best_trial
    best_params = {
        "learning_rate": round(best.params["learning_rate"], 8),
        "weight_decay": best.params["weight_decay"],
        "lora_rank": best.params["lora_rank"],
        "lora_alpha": best.params["lora_rank"] * best.params["lora_alpha_mult"],
        "lora_dropout": best.params["lora_dropout"],
        "lora_target_modules": TARGET_MODULE_PRESETS[best.params["target_modules"]],
    }

    summary = {
        "best_trial_number": best.number,
        "best_eval_loss": best.value,
        "best_params": best_params,
        "trials": [
            {
                "number": t.number,
                "state": t.state.name,
                "value": t.value,
                "params": t.params,
            }
            for t in study.trials
        ],
    }

    report_path = output_dir / "best_params.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== OPTUNA STUDY COMPLETE ===", flush=True)
    print(f"Best trial: #{best.number}, eval_loss={best.value:.6f}", flush=True)
    print(f"Best params: {json.dumps(best_params, indent=2)}", flush=True)
    print(f"Report: {report_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna HPO for Qwen2.5-1.5B LoRA")
    parser.add_argument("--n-trials", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--output", type=str, default="artifacts/optuna")
    args = parser.parse_args()

    run_study(
        output_rel=args.output,
        n_trials=args.n_trials,
        max_steps=args.max_steps,
        eval_steps=args.eval_steps,
    )


if __name__ == "__main__":
    main()
