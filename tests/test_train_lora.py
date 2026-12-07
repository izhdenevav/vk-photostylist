import json
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from vk_photostylist.commands import _compose_config
from vk_photostylist.infer.styles import Style, get_style_values
from vk_photostylist.train.train_lora import ROOT, encode_row, read_rows, split_rows


def test_read_rows_valid_and_skips_blank_lines(tmp_path: Path):
    data_file = tmp_path / "styles.jsonl"
    data_file.write_text(
        '\n{"text": "сделай чб", "style": "monochrome"}\n\n{"text": "сепия", "style": "sepia"}\n',
        encoding="utf-8",
    )

    rows = read_rows(data_file)
    assert len(rows) == 2
    assert rows[0] == {"text": "сделай чб", "style": "monochrome"}
    assert rows[1] == {"text": "сепия", "style": "sepia"}


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"text": "   ", "style": "monochrome"}, "Invalid text"),
        ({"text": 123, "style": "monochrome"}, "Invalid text"),
        ({"style": "monochrome"}, "Invalid text"),
        ({"text": "сделай чб", "style": "invalid_style"}, "Invalid style"),
        ({"text": "сделай чб"}, "Invalid style"),
    ],
)
def test_read_rows_rejects_invalid_entries(tmp_path: Path, payload: dict, match: str):
    data_file = tmp_path / "bad.jsonl"
    data_file.write_text(
        json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match=match):
        read_rows(data_file)


def test_raw_dataset_is_valid_and_covers_all_styles():
    data_path = ROOT / "src" / "data" / "raw" / "styles.jsonl"
    if not data_path.is_file():
        pytest.skip("Dataset not pulled via DVC")

    rows = read_rows(data_path)
    assert len(rows) > 0

    counts = Counter(row["style"] for row in rows)
    assert set(counts.keys()) == get_style_values()
    for style, count in counts.items():
        assert count >= 100, f"Too few examples for style {style}: {count}"


def test_split_rows_is_stratified_disjoint_and_deterministic():
    styles = sorted(get_style_values())
    rows = [
        {"text": f"request {i}", "style": style} for style in styles for i in range(20)
    ]

    splits_a = split_rows(rows, seed=42)
    splits_b = split_rows(rows, seed=42)
    splits_c = split_rows(rows, seed=7)

    assert splits_a == splits_b
    assert splits_a != splits_c

    train, val, test = splits_a["train"], splits_a["validation"], splits_a["test"]
    assert len(train) == int(len(rows) * 0.70)
    assert len(val) == int(len(rows) * 0.15)
    assert len(test) == int(len(rows) * 0.15)

    all_indices = train + val + test
    assert len(set(all_indices)) == len(rows)
    assert sorted(all_indices) == list(range(len(rows)))

    # Stratification: each style is present in every split in exact proportion
    for split_name, expected_per_style in (
        ("train", 14),
        ("validation", 3),
        ("test", 3),
    ):
        split_counts = Counter(rows[idx]["style"] for idx in splits_a[split_name])
        assert set(split_counts.keys()) == set(styles)
        assert all(count == expected_per_style for count in split_counts.values())


def test_encode_row_masks_prompt_and_appends_eos():
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 999
    tokenizer.apply_chat_template.return_value = [1, 2, 3, 4]
    tokenizer.encode.return_value = [10, 11, 12]

    row = {"text": "  сделай резче  ", "style": Style.SHARPEN.value}
    encoded = encode_row(row, tokenizer, "SYSTEM")

    assert encoded["input_ids"] == [1, 2, 3, 4, 10, 11, 12, 999]
    assert encoded["attention_mask"] == [1] * 8
    assert encoded["labels"] == [-100, -100, -100, -100, 10, 11, 12, 999]
    assert (
        len(encoded["input_ids"])
        == len(encoded["attention_mask"])
        == len(encoded["labels"])
    )

    messages = tokenizer.apply_chat_template.call_args.args[0]
    assert messages == [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "сделай резче"},
    ]
    tokenizer.encode.assert_called_once_with(
        '{"style": "sharpen"}', add_special_tokens=False
    )


def test_train_config_has_valid_hyperparameters():
    cfg = _compose_config()
    assert cfg.model.name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg.model.lora_rank > 0
    assert cfg.model.lora_alpha > 0
    assert 0 <= cfg.model.lora_dropout < 1
    assert cfg.train.epochs > 0
    assert cfg.train.batch_size > 0
    assert cfg.train.gradient_accumulation > 0
    assert 0 < cfg.train.learning_rate < 1
    assert cfg.logging.tracking_uri == "http://127.0.0.1:8080"
    assert cfg.logging.plots_dir == "plots"
    assert 0 < cfg.data.test_size < 1
