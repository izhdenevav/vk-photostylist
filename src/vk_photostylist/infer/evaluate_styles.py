import json
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from sklearn.metrics import accuracy_score, f1_score
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from vk_photostylist.infer.styles import get_style_values

ROOT = Path(__file__).resolve().parents[3]
RUN_DIR = ROOT / "artifacts" / "qwen2.5-1.5b"
ADAPTER_DIR = RUN_DIR / "adapter"
DATA_PATH = ROOT / "src" / "data" / "raw" / "styles.jsonl"
RESULT_DIR = RUN_DIR / "test_results"
BATCH_SIZE = 4
INVALID = "__invalid__"


def read_test_rows():
    with DATA_PATH.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]

    splits = json.loads((RUN_DIR / "splits.json").read_text(encoding="utf-8"))
    all_indices = splits["train"] + splits["validation"] + splits["test"]

    if sorted(all_indices) != list(range(len(rows))):
        raise ValueError("Saved splits do not match the dataset")

    return [
        {"row_index": index, "text": rows[index]["text"], "style": rows[index]["style"]}
        for index in splits["test"]
    ]


def parse_style(raw, styles):
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return INVALID

    if not isinstance(data, dict) or set(data) != {"style"}:
        return INVALID

    style = data["style"]
    if isinstance(style, str) and style in styles:
        return style

    return INVALID


@torch.inference_mode()
def generate_answers(model, tokenizer, prompts, name):
    model.eval()
    answers = []

    for start in tqdm(range(0, len(prompts), BATCH_SIZE), desc=name):
        batch = tokenizer(
            prompts[start : start + BATCH_SIZE],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(model.device)

        generated = model.generate(
            **batch,
            do_sample=False,
            num_beams=1,
            max_new_tokens=50,
            pad_token_id=tokenizer.pad_token_id,
        )

        prompt_width = batch["input_ids"].shape[1]
        texts = tokenizer.batch_decode(
            generated[:, prompt_width:],
            skip_special_tokens=True,
        )
        answers.extend(text.strip() for text in texts)

    return answers


def evaluate(rows, answers, styles, name):
    expected = [row["style"] for row in rows]
    predicted = [parse_style(answer, styles) for answer in answers]

    for row, answer, prediction in zip(rows, answers, predicted, strict=True):
        row[f"{name}_raw"] = answer
        row[f"{name}_style"] = prediction

    return {
        "correct": sum(
            exp_style == pred_style
            for exp_style, pred_style in zip(expected, predicted, strict=True)
        ),
        "total": len(rows),
        "accuracy": accuracy_score(expected, predicted),
        "macro_f1": f1_score(
            expected,
            predicted,
            labels=sorted(styles),
            average="macro",
            zero_division=0,
        ),
        "valid_json_rate": sum(pred != INVALID for pred in predicted) / len(rows),
    }


def main():
    rows = read_test_rows()
    styles = get_style_values()
    system_prompt = (RUN_DIR / "system_prompt.txt").read_text(encoding="utf-8")
    adapter_config = PeftConfig.from_pretrained(ADAPTER_DIR)

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    tokenizer.padding_side = "left"

    prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": row["text"].strip()},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in rows
    ]

    model = AutoModelForCausalLM.from_pretrained(
        adapter_config.base_model_name_or_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda")

    print(f"Test requests: {len(rows)}", flush=True)

    base_answers = generate_answers(model, tokenizer, prompts, "Base")
    base_metrics = evaluate(rows, base_answers, styles, "base")

    model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    lora_answers = generate_answers(model, tokenizer, prompts, "LoRA")
    lora_metrics = evaluate(rows, lora_answers, styles, "lora")

    metrics = {"base": base_metrics, "lora": lora_metrics}

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    with (RESULT_DIR / "predictions.jsonl").open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")

    print()
    print(
        f"{'Model':<8} {'Correct':>10} {'Accuracy':>10} {'Macro F1':>10} {'Valid JSON':>12}"
    )
    for name, values in metrics.items():
        correct = f"{values['correct']}/{values['total']}"
        print(
            f"{name:<8} {correct:>10} "
            f"{values['accuracy']:>10.2%} "
            f"{values['macro_f1']:>10.4f} "
            f"{values['valid_json_rate']:>12.2%}"
        )

    print(f"\nResults: {RESULT_DIR}")


if __name__ == "__main__":
    main()
