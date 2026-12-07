from pathlib import Path
from typing import Any

import fire
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def _compose_config(overrides: list[str] | None = None) -> DictConfig:
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides or [])


class Commands:
    """Unified CLI for vk-photostylist (Fire + Hydra Compose API)."""

    def download(self, output: str | None = None, max_rows: int = 500) -> str:
        """Pull dataset via DVC or download open dataset fallback."""
        from vk_photostylist.data.download import download_data

        cfg = _compose_config()
        target = Path(output) if output else ROOT / cfg.data.path
        result = download_data(output_path=target, max_rows=max_rows)
        return str(result)

    def train(self, *overrides: str) -> str:
        """Train Qwen2.5-1.5B LoRA style classifier with Hydra config."""
        from vk_photostylist.train.train_lora import run_training

        cfg = _compose_config(list(overrides))
        adapter_path = run_training(cfg)
        return str(adapter_path)

    def tune(
        self,
        n_trials: int = 6,
        max_steps: int = 50,
        eval_steps: int = 25,
        output: str = "artifacts/optuna",
    ) -> dict[str, Any]:
        """Run Optuna hyperparameter search for LoRA."""
        from vk_photostylist.train.tune_lora import run_study

        return run_study(
            output_rel=output,
            n_trials=n_trials,
            max_steps=max_steps,
            eval_steps=eval_steps,
        )

    def export(
        self,
        adapter_dir: str | None = None,
        output_dir: str | None = None,
        skip_benchmark: bool = False,
    ) -> dict[str, Any] | None:
        """Merge LoRA weights into base model and benchmark inference latency."""
        from vk_photostylist.infer.export_merged import run_export

        cfg = _compose_config()
        return run_export(
            adapter_dir=adapter_dir or str(ROOT / cfg.model.adapter_dir),
            output_dir=output_dir or str(ROOT / cfg.model.merged_dir),
            skip_benchmark=skip_benchmark,
        )

    def export_onnx(
        self,
        merged_dir: str | None = None,
        output_dir: str = "artifacts/onnx",
        opset_version: int = 17,
        verify: bool = True,
    ) -> dict[str, Any]:
        """Export merged Qwen2.5-1.5B model to ONNX and verify in ONNX Runtime."""
        from vk_photostylist.infer.export_onnx import export_to_onnx

        cfg = _compose_config()
        return export_to_onnx(
            merged_dir=merged_dir or str(ROOT / cfg.model.merged_dir),
            output_dir=str(ROOT / output_dir),
            adapter_dir=str(ROOT / cfg.model.adapter_dir),
            opset_version=opset_version,
            verify=verify,
        )

    def export_tensorrt(
        self,
        onnx_path: str = "artifacts/onnx/model.onnx",
        engine_path: str = "artifacts/tensorrt/model.engine",
        fp16: bool = True,
        use_docker: bool = False,
    ) -> dict[str, Any]:
        """Convert exported ONNX model into a TensorRT FP16 engine."""
        from vk_photostylist.infer.export_tensorrt import export_to_tensorrt

        return export_to_tensorrt(
            onnx_path=str(ROOT / onnx_path),
            engine_path=str(ROOT / engine_path),
            fp16=fp16,
            use_docker=use_docker,
        )

    def infer_triton(
        self,
        text: str,
        server_url: str = "http://127.0.0.1:8000",
        model_name: str = "style_classifier",
    ) -> dict[str, str]:
        """Classify a text request via a running Triton Inference Server."""
        from vk_photostylist.infer.triton_client import TritonStyleClient

        client = TritonStyleClient(server_url=server_url, model_name=model_name)
        style = client.classify(text)
        return {"style": style.value}

    def infer(
        self,
        text: str,
        image_path: str | None = None,
        output_path: str | None = None,
        model_dir: str | None = None,
        merge_adapter: bool = False,
    ) -> dict[str, str]:
        """Classify a text request and optionally apply the selected style to an image."""
        from vk_photostylist.infer.local_classifier import LocalStyleClassifier
        from vk_photostylist.serving.styles import apply_style

        cfg = _compose_config()
        resolved_model = Path(model_dir) if model_dir else ROOT / cfg.model.adapter_dir
        classifier = LocalStyleClassifier(
            model_dir=resolved_model,
            merge_adapter=merge_adapter,
            max_new_tokens=cfg.model.max_new_tokens,
        )
        style = classifier.classify(text)
        response = {"style": style.value}

        if image_path:
            source_path = Path(image_path).resolve()
            styled_bytes = apply_style(source_path.read_bytes(), style.value)
            target_path = (
                Path(output_path).resolve()
                if output_path
                else source_path.with_name(f"{source_path.stem}_{style.value}.jpg")
            )
            target_path.write_bytes(styled_bytes)
            response["output_path"] = str(target_path)

        return response

    def bot(self) -> None:
        """Start the VK photo stylization bot."""
        from vk_photostylist.serving.vk_bot import main as run_vk_bot

        run_vk_bot()


def main() -> None:
    fire.Fire(Commands)


if __name__ == "__main__":
    main()
