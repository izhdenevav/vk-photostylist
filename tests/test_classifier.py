import json
from unittest.mock import MagicMock

import pytest
import torch
from huggingface_hub import try_to_load_from_cache
from peft import PeftConfig

from vk_photostylist.infer.local_classifier import (
    DEFAULT_ADAPTER_DIR,
    LocalStyleClassifier,
)
from vk_photostylist.infer.prompts import build_system_prompt
from vk_photostylist.infer.styles import STYLE_DESCRIPTIONS, Style, get_style_values

EXPECTED_STYLES = {
    "monochrome",
    "sepia",
    "contrast",
    "film_grain",
    "vignette",
    "cool_tone",
    "warm_tone",
    "sharpen",
    "soft_focus",
    "pixelate",
    "default",
}


def test_styles_enum_and_descriptions_are_complete():
    values = get_style_values()
    assert values == EXPECTED_STYLES
    assert len(Style) == 11
    assert set(STYLE_DESCRIPTIONS.keys()) == set(Style)
    for style, description in STYLE_DESCRIPTIONS.items():
        assert isinstance(description, str)
        assert description.strip(), f"Empty description for style {style}"


def test_system_prompt_contains_all_styles_and_json_contract():
    prompt = build_system_prompt()
    assert prompt == prompt.strip()
    assert '{"style": "style"}' in prompt
    assert '"default"' in prompt

    for style, description in STYLE_DESCRIPTIONS.items():
        assert f"- {style.value}:" in prompt
        assert description in prompt


@pytest.mark.parametrize("style", list(Style))
def test_parse_style_accepts_every_valid_style(style: Style):
    raw = json.dumps({"style": style.value})
    assert LocalStyleClassifier._parse_style(raw) is style
    assert LocalStyleClassifier._parse_style(f"  {raw}\n") is style


@pytest.mark.parametrize(
    "raw_answer",
    [
        "",
        "   ",
        "monochrome",
        '```json\n{"style": "monochrome"}\n```',
        '{"style": "monochrome"} лишний текст',
        '{"style": "unknown_style"}',
        '{"style": "MONOCHROME"}',
        '{"style": 123}',
        '{"style": null}',
        '{"style": ["monochrome"]}',
        '{"filter": "monochrome"}',
        '{"style": "monochrome", "extra": true}',
        "[]",
        '"monochrome"',
        '{"style": "sepia"',
    ],
)
def test_parse_style_falls_back_to_default_on_invalid_output(raw_answer: str):
    assert LocalStyleClassifier._parse_style(raw_answer) is Style.DEFAULT


def _make_stub_classifier(
    decoded_answer: str,
) -> tuple[LocalStyleClassifier, MagicMock, MagicMock]:
    classifier = LocalStyleClassifier.__new__(LocalStyleClassifier)
    classifier.device = torch.device("cpu")
    classifier.system_prompt = build_system_prompt()
    classifier.max_new_tokens = 50

    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0
    prompt_ids = torch.tensor([[10, 20, 30]], dtype=torch.long)
    chat_inputs = MagicMock()
    chat_inputs.to.return_value = {
        "input_ids": prompt_ids,
        "attention_mask": torch.ones_like(prompt_ids),
    }
    tokenizer.apply_chat_template.return_value = chat_inputs
    tokenizer.decode.return_value = decoded_answer

    model = MagicMock()
    model.generate.return_value = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long)

    classifier.tokenizer = tokenizer
    classifier.model = model
    return classifier, tokenizer, model


@pytest.mark.parametrize("empty_text", ["", "   ", "\n\t  "])
def test_local_classifier_empty_input_short_circuits(empty_text: str):
    classifier, tokenizer, model = _make_stub_classifier('{"style": "sepia"}')

    result = classifier.classify(empty_text)

    assert result is Style.DEFAULT
    tokenizer.apply_chat_template.assert_not_called()
    model.generate.assert_not_called()


def test_local_classifier_classify_valid_and_decodes_only_generated_tokens():
    classifier, tokenizer, model = _make_stub_classifier('{"style": "vignette"}')

    result = classifier.classify("  добавь виньетку  ")

    assert result is Style.VIGNETTE

    messages = tokenizer.apply_chat_template.call_args.args[0]
    assert messages == [
        {"role": "system", "content": classifier.system_prompt},
        {"role": "user", "content": "добавь виньетку"},
    ]
    model.generate.assert_called_once()
    decoded_tokens = tokenizer.decode.call_args.args[0]
    assert torch.equal(decoded_tokens, torch.tensor([40, 50], dtype=torch.long))


def test_local_classifier_classify_falls_back_on_garbage_generation():
    classifier, _, _ = _make_stub_classifier("я думаю это винтажный стиль")

    result = classifier.classify("сделай красиво")

    assert result is Style.DEFAULT


def test_infer_package_exports_local_classifier():
    from vk_photostylist.infer import LocalStyleClassifier as ExportedClassifier

    assert ExportedClassifier is LocalStyleClassifier


def test_benchmark_classifier_reports_metrics():
    from vk_photostylist.infer.export_merged import benchmark_classifier

    classifier, _, _ = _make_stub_classifier('{"style": "monochrome"}')
    stats = benchmark_classifier(
        classifier, ["сделай чб", "монохром"], warmup=1, repeats=2
    )

    assert stats["device"] == "cpu"
    assert stats["num_runs"] == 4
    assert stats["mean_ms"] >= 0
    assert stats["median_ms"] >= 0
    assert stats["p95_ms"] >= 0
    assert stats["throughput_rps"] > 0
    assert stats["predictions"] == ["monochrome", "monochrome"]


def test_default_lora_adapter_files_and_config():
    if not (DEFAULT_ADAPTER_DIR / "adapter_config.json").is_file():
        pytest.skip("LoRA adapter not pulled via DVC")

    assert DEFAULT_ADAPTER_DIR.is_dir()
    assert (DEFAULT_ADAPTER_DIR / "adapter_model.safetensors").is_file()
    assert (DEFAULT_ADAPTER_DIR / "adapter_model.safetensors").stat().st_size > 0

    config = PeftConfig.from_pretrained(str(DEFAULT_ADAPTER_DIR))
    assert config.base_model_name_or_path == "Qwen/Qwen2.5-1.5B-Instruct"
    assert config.r > 0
    assert config.lora_alpha > 0
    assert {"q_proj", "v_proj"}.issubset(set(config.target_modules))


def test_local_classifier_end_to_end_if_base_model_cached():
    if not (DEFAULT_ADAPTER_DIR / "adapter_config.json").is_file():
        pytest.skip("LoRA adapter not pulled via DVC")
    cached = try_to_load_from_cache("Qwen/Qwen2.5-1.5B-Instruct", "config.json")
    if not isinstance(cached, str):
        pytest.skip(
            "Base model Qwen/Qwen2.5-1.5B-Instruct is not in active Hugging Face cache"
        )

    classifier = LocalStyleClassifier()
    cases = [
        ("сделай фото черно-белым", Style.MONOCHROME),
        ("добавь виньетку по краям", Style.VIGNETTE),
        ("сделай фото теплее", Style.WARM_TONE),
        ("убери человека с заднего плана", Style.DEFAULT),
        ("   ", Style.DEFAULT),
    ]
    for query, expected in cases:
        assert classifier.classify(query) is expected
