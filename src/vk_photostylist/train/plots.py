import json
from pathlib import Path

import matplotlib
import numpy as np


def _get_pyplot():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_training_curves(
    log_history: list[dict],
    plots_dir: Path,
    run_label: str = "LoRA v3",
) -> list[Path]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    train_entries = [
        entry for entry in log_history if "loss" in entry and "step" in entry
    ]
    if not train_entries:
        return saved

    steps = [entry["step"] for entry in train_entries]
    losses = [entry["loss"] for entry in train_entries]
    grad_norms = [entry.get("grad_norm", 0.0) for entry in train_entries]
    learning_rates = [entry.get("learning_rate", 0.0) for entry in train_entries]

    plt = _get_pyplot()
    loss_path = plots_dir / "train_loss_curve.png"
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(
        steps,
        losses,
        marker="o",
        linewidth=2,
        markersize=4,
        label=f"{run_label} train loss",
    )
    eval_entries = [entry for entry in log_history if "eval_loss" in entry]
    if eval_entries:
        eval_steps = [entry["step"] for entry in eval_entries]
        eval_losses = [entry["eval_loss"] for entry in eval_entries]
        ax.scatter(
            eval_steps,
            eval_losses,
            color="#d62728",
            s=70,
            zorder=5,
            label=f"Eval loss ({eval_losses[-1]:.4f})",
        )
    ax.set_title(f"Training & Validation Loss ({run_label})")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(loss_path)
    plt.close(fig)
    saved.append(loss_path)

    dynamics_path = plots_dir / "lr_and_grad_norm.png"
    fig, (ax_lr, ax_gn) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    ax_lr.plot(steps, learning_rates, color="#1f77b4", linewidth=2)
    ax_lr.set_title("Cosine Learning Rate Schedule")
    ax_lr.set_xlabel("Step")
    ax_lr.set_ylabel("Learning Rate")
    ax_lr.grid(True, linestyle="--", alpha=0.4)

    ax_gn.plot(steps, grad_norms, color="#ff7f0e", marker=".", linewidth=1.8)
    ax_gn.set_title("Gradient Norm")
    ax_gn.set_xlabel("Step")
    ax_gn.set_ylabel("L2 Norm")
    ax_gn.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(dynamics_path)
    plt.close(fig)
    saved.append(dynamics_path)

    return saved


def save_metrics_comparison(metrics: dict, plots_dir: Path) -> Path:
    plt = _get_pyplot()
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_path = plots_dir / "metrics_comparison.png"

    ood_keys = [
        ("base_ood", "Base Qwen"),
        ("v1_ood", "LoRA v1"),
        ("v2_ood", "LoRA v2\n(expanded data)"),
        ("v3_ood", "LoRA v3\n(+ Optuna HPO)"),
    ]
    labels = [label for key, label in ood_keys if key in metrics]
    accuracies = [
        metrics[key]["accuracy"] * 100 for key, _ in ood_keys if key in metrics
    ]
    macro_f1s = [
        metrics[key]["macro_f1"] * 100 for key, _ in ood_keys if key in metrics
    ]
    valid_jsons = [
        metrics[key]["valid_json_rate"] * 100 for key, _ in ood_keys if key in metrics
    ]

    positions = np.arange(len(labels))
    bar_width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    bars_acc = ax.bar(
        positions - bar_width, accuracies, bar_width, label="Accuracy (%)"
    )
    bars_f1 = ax.bar(positions, macro_f1s, bar_width, label="Macro F1 (%)")
    bars_json = ax.bar(
        positions + bar_width, valid_jsons, bar_width, label="Valid JSON (%)"
    )

    for group in (bars_acc, bars_f1, bars_json):
        for bar in group:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_title("Out-of-Distribution Style Classification Quality (55 Live Queries)")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_latency_benchmark(benchmark: dict, plots_dir: Path) -> Path:
    plt = _get_pyplot()
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_path = plots_dir / "latency_benchmark.png"

    peft = benchmark["peft_lora"]
    merged = benchmark["merged_standalone"]
    metric_names = ["Mean", "Median", "p95"]
    peft_values = [peft["mean_ms"], peft["median_ms"], peft["p95_ms"]]
    merged_values = [merged["mean_ms"], merged["median_ms"], merged["p95_ms"]]

    positions = np.arange(len(metric_names))
    bar_width = 0.34

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    bars_peft = ax.bar(
        positions - bar_width / 2, peft_values, bar_width, label="PEFT LoRA"
    )
    bars_merged = ax.bar(
        positions + bar_width / 2,
        merged_values,
        bar_width,
        label=f"Merged Standalone ({benchmark['speedup_ratio']:.2f}x faster)",
    )

    for group in (bars_peft, bars_merged):
        for bar in group:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f} ms",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_title("Inference Latency on RTX 4070 (PEFT LoRA vs Merged Model)")
    ax.set_xticks(positions)
    ax.set_xticklabels(metric_names)
    ax.set_ylabel("Latency (ms / request)")
    ax.set_ylim(0, max(peft_values) * 1.2)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_project_plots(root: Path) -> list[Path]:
    plots_dir = root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    state_path = (
        root / "artifacts" / "qwen2.5-1.5b-v3" / "checkpoints" / "trainer_state.json"
    )
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        saved.extend(
            save_training_curves(state.get("log_history", []), plots_dir, "LoRA v3")
        )

    metrics_path = (
        root / "artifacts" / "qwen2.5-1.5b-v3" / "test_results" / "metrics.json"
    )
    metrics_data = {}
    if metrics_path.is_file():
        metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
        saved.append(save_metrics_comparison(metrics_data, plots_dir))

    bench_path = root / "artifacts" / "qwen2.5-1.5b-merged" / "benchmark.json"
    bench_data = {}
    if bench_path.is_file():
        bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
        saved.append(save_latency_benchmark(bench_data, plots_dir))

    optuna_path = root / "artifacts" / "optuna" / "best_params.json"
    optuna_data = (
        json.loads(optuna_path.read_text(encoding="utf-8"))
        if optuna_path.is_file()
        else {}
    )

    summary = {
        "metrics": metrics_data,
        "latency_benchmark": bench_data,
        "optuna_best_params": optuna_data.get("best_params", {}),
        "optuna_best_eval_loss": optuna_data.get("best_eval_loss"),
    }
    summary_path = plots_dir / "experiment_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    saved.append(summary_path)
    return saved
