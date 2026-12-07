import gc
import json
import statistics
import time
from pathlib import Path

import fire
import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from vk_photostylist.data.download import ensure_adapter
from vk_photostylist.infer.local_classifier import (
    DEFAULT_ADAPTER_DIR,
    LocalStyleClassifier,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MERGED_DIR = ROOT / "artifacts" / "qwen2.5-1.5b-merged"

BENCHMARK_QUERIES = [
    "сделай фото черно-белым",
    "добавь виньетку по краям",
    "хочу тёплый закатный свет",
    "почётче плиз, мыльно вышло",
    "как в майнкрафте 8 бит",
    "убери человека с заднего плана",
    "лёгкая дымка и мягкий фокус",
    "эффект старой плёночной камеры",
    "переведи в холодную зимнюю гамму",
    "добавь контраста и глубины",
    "старинная фотография в сепии",
    "поверни картинку на 90 градусов",
]


def export_merged_model(
    adapter_dir: Path | str = DEFAULT_ADAPTER_DIR,
    output_dir: Path | str = DEFAULT_MERGED_DIR,
    local_files_only: bool = True,
) -> Path:
    adapter_path = ensure_adapter(Path(adapter_dir), repo_root=ROOT)
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    adapter_config = PeftConfig.from_pretrained(str(adapter_path))
    base_model_name = adapter_config.base_model_name_or_path

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name, local_files_only=local_files_only
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=dtype,
        attn_implementation="sdpa",
        local_files_only=local_files_only,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    merged_model = peft_model.merge_and_unload()

    merged_model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)

    del merged_model, peft_model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return output_path


def benchmark_classifier(
    classifier: LocalStyleClassifier,
    queries: list[str],
    warmup: int = 2,
    repeats: int = 2,
) -> dict:
    for query in queries[:warmup]:
        classifier.classify(query)

    if classifier.device.type == "cuda":
        torch.cuda.synchronize()

    latencies_ms: list[float] = []
    predictions: list[str] = []

    for rep in range(repeats):
        for query in queries:
            if classifier.device.type == "cuda":
                torch.cuda.synchronize()
            started_at = time.perf_counter()
            style = classifier.classify(query)
            if classifier.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            latencies_ms.append(elapsed_ms)
            if rep == 0:
                predictions.append(style.value)

    sorted_ms = sorted(latencies_ms)
    p95_idx = min(len(sorted_ms) - 1, int(len(sorted_ms) * 0.95))
    mean_ms = statistics.mean(latencies_ms)
    return {
        "device": str(classifier.device),
        "num_runs": len(latencies_ms),
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(statistics.median(latencies_ms), 2),
        "p95_ms": round(sorted_ms[p95_idx], 2),
        "throughput_rps": round(1000.0 / mean_ms, 2),
        "predictions": predictions,
    }


def run_export(
    adapter_dir: str = str(DEFAULT_ADAPTER_DIR),
    output_dir: str = str(DEFAULT_MERGED_DIR),
    skip_benchmark: bool = False,
) -> dict | None:
    print(f"Merging {adapter_dir} -> {output_dir} ...", flush=True)
    merged_dir = export_merged_model(adapter_dir, output_dir)
    print(f"Saved merged model to {merged_dir}", flush=True)

    if skip_benchmark:
        return None

    peft_clf = LocalStyleClassifier(adapter_dir, merge_adapter=False)
    peft_stats = benchmark_classifier(peft_clf, BENCHMARK_QUERIES)
    del peft_clf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merged_clf = LocalStyleClassifier(merged_dir)
    merged_stats = benchmark_classifier(merged_clf, BENCHMARK_QUERIES)
    del merged_clf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    exact_match = peft_stats["predictions"] == merged_stats["predictions"]
    speedup = round(peft_stats["mean_ms"] / merged_stats["mean_ms"], 3)

    report = {
        "exact_prediction_match": exact_match,
        "speedup_ratio": speedup,
        "peft_lora": {
            key: val for key, val in peft_stats.items() if key != "predictions"
        },
        "merged_standalone": {
            key: val for key, val in merged_stats.items() if key != "predictions"
        },
    }
    report_path = merged_dir / "benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== LATENCY BENCHMARK (PEFT vs MERGED) ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    if not exact_match:
        raise RuntimeError("Merged model predictions differ from PEFT model!")
    return report


def main() -> None:
    fire.Fire(run_export)


if __name__ == "__main__":
    main()
