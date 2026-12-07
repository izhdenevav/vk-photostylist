import gc
import json
from pathlib import Path

import fire
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from vk_photostylist.infer.export_merged import DEFAULT_MERGED_DIR, export_merged_model
from vk_photostylist.infer.local_classifier import DEFAULT_ADAPTER_DIR
from vk_photostylist.infer.prompts import build_system_prompt

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ONNX_DIR = ROOT / "artifacts" / "onnx"


class _CausalLMLogitsWrapper(torch.nn.Module):
    """Exports pure forward pass (input_ids, attention_mask) -> logits without KV-cache."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return outputs.logits


def export_to_onnx(
    merged_dir: Path | str = DEFAULT_MERGED_DIR,
    output_dir: Path | str = DEFAULT_ONNX_DIR,
    adapter_dir: Path | str = DEFAULT_ADAPTER_DIR,
    opset_version: int = 17,
    verify: bool = True,
) -> dict:
    merged_path = Path(merged_dir).resolve()
    if not (merged_path / "config.json").is_file():
        merged_path = export_merged_model(
            adapter_dir=adapter_dir, output_dir=merged_path
        )

    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    onnx_file = output_path / "model.onnx"

    tokenizer = AutoTokenizer.from_pretrained(str(merged_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(merged_path),
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    )
    model.eval()
    wrapper = _CausalLMLogitsWrapper(model)

    sample_messages = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": "сделай фото черно-белым"},
    ]
    sample_inputs = tokenizer.apply_chat_template(
        sample_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_ids = sample_inputs["input_ids"]
    attention_mask = sample_inputs["attention_mask"]

    with torch.inference_mode():
        torch_logits = wrapper(input_ids, attention_mask).numpy()
        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask),
            str(onnx_file),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size", 1: "sequence_length"},
            },
            opset_version=opset_version,
            do_constant_folding=True,
            dynamo=False,
        )

    tokenizer.save_pretrained(output_path)

    del wrapper, model
    gc.collect()

    report: dict = {
        "onnx_path": str(onnx_file),
        "opset_version": opset_version,
        "sample_seq_len": int(input_ids.shape[1]),
    }

    if verify:
        session = ort.InferenceSession(
            str(onnx_file), providers=["CPUExecutionProvider"]
        )
        ort_logits = session.run(
            ["logits"],
            {
                "input_ids": input_ids.numpy(),
                "attention_mask": attention_mask.numpy(),
            },
        )[0]
        max_abs_diff = float(np.max(np.abs(torch_logits - ort_logits)))
        torch_next_token = int(np.argmax(torch_logits[0, -1]))
        ort_next_token = int(np.argmax(ort_logits[0, -1]))
        report.update(
            {
                "verified_in_onnxruntime": True,
                "max_abs_diff": round(max_abs_diff, 6),
                "next_token_match": torch_next_token == ort_next_token,
                "predicted_next_token": tokenizer.decode([ort_next_token]),
            }
        )

    report_path = output_path / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    fire.Fire(export_to_onnx)


if __name__ == "__main__":
    main()
