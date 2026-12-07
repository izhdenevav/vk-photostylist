import json
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from vk_photostylist.data.download import ensure_adapter
from vk_photostylist.infer.prompts import build_system_prompt
from vk_photostylist.infer.styles import Style

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ADAPTER_DIR = ROOT / "models" / "qwen2.5-1.5b-styles-lora"
DEFAULT_MAX_NEW_TOKENS = 50


class LocalStyleClassifier:
    def __init__(
        self,
        model_dir: str | Path = DEFAULT_ADAPTER_DIR,
        merge_adapter: bool = False,
        device: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> None:
        model_path = Path(model_dir).resolve()
        if not model_path.exists():
            model_path = ensure_adapter(model_path, repo_root=ROOT)
        is_adapter = (model_path / "adapter_config.json").is_file()
        self.max_new_tokens = max_new_tokens

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        dtype = torch.float32
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        self.system_prompt = build_system_prompt()

        if is_adapter:
            adapter_config = PeftConfig.from_pretrained(str(model_path))
            base_model_name = adapter_config.base_model_name_or_path
            self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                dtype=dtype,
                attn_implementation="eager",
            )
            peft_model = PeftModel.from_pretrained(base_model, str(model_path))
            self.model = peft_model.merge_and_unload() if merge_adapter else peft_model
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_path),
                dtype=dtype,
                # attn_implementation="sdpa",
                attn_implementation="eager",
            )

        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def classify(self, text: str) -> Style:
        text = text.strip()
        if not text:
            return Style.DEFAULT

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": text},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        output = self.model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=self.max_new_tokens,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        prompt_length = inputs["input_ids"].shape[1]
        answer = self.tokenizer.decode(
            output[0, prompt_length:],
            skip_special_tokens=True,
        )
        return self._parse_style(answer)

    @staticmethod
    def _parse_style(answer: str) -> Style:
        try:
            data = json.loads(answer)
        except json.JSONDecodeError:
            return Style.DEFAULT

        if not isinstance(data, dict) or set(data) != {"style"}:
            return Style.DEFAULT

        value = data["style"]
        if not isinstance(value, str):
            return Style.DEFAULT

        try:
            return Style(value)
        except ValueError:
            return Style.DEFAULT
