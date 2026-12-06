import json
from pathlib import Path

import pytest

from vk_photostylist.infer import evaluate_styles
from vk_photostylist.infer.styles import Style, get_style_values


@pytest.mark.parametrize("style", list(Style))
def test_evaluate_parse_style_valid(style: Style):
    styles = get_style_values()
    assert (
        evaluate_styles.parse_style(json.dumps({"style": style.value}), styles)
        == style.value
    )


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "monochrome",
        '{"style": "unknown"}',
        '{"style": 42}',
        '{"style": "sepia", "extra": 1}',
        '["sepia"]',
    ],
)
def test_evaluate_parse_style_invalid(raw: str):
    styles = get_style_values()
    assert evaluate_styles.parse_style(raw, styles) == evaluate_styles.INVALID


def test_evaluate_computes_exact_metrics_and_annotates_rows():
    styles = {"monochrome", "sepia", "default"}
    rows = [
        {"row_index": 0, "text": "чб", "style": "monochrome"},
        {"row_index": 1, "text": "сепия", "style": "sepia"},
        {"row_index": 2, "text": "убери фон", "style": "default"},
        {"row_index": 3, "text": "старое фото", "style": "sepia"},
    ]
    answers = [
        '{"style": "monochrome"}',  # correct
        '{"style": "sepia"}',  # correct
        '{"style": "monochrome"}',  # valid JSON, wrong class
        "невалидный json",  # invalid JSON
    ]

    metrics = evaluate_styles.evaluate(rows, answers, styles, "lora")

    assert metrics["correct"] == 2
    assert metrics["total"] == 4
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["valid_json_rate"] == pytest.approx(0.75)
    assert 0.0 < metrics["macro_f1"] < 1.0

    assert [row["lora_style"] for row in rows] == [
        "monochrome",
        "sepia",
        "monochrome",
        evaluate_styles.INVALID,
    ]
    assert [row["lora_raw"] for row in rows] == answers


def test_evaluate_perfect_predictions_give_one():
    styles = {"monochrome", "sepia"}
    rows = [
        {"row_index": 0, "text": "чб", "style": "monochrome"},
        {"row_index": 1, "text": "сепия", "style": "sepia"},
    ]
    answers = ['{"style": "monochrome"}', '{"style": "sepia"}']

    metrics = evaluate_styles.evaluate(rows, answers, styles, "base")

    assert metrics["correct"] == 2
    assert metrics["total"] == 2
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["valid_json_rate"] == pytest.approx(1.0)


def test_read_test_rows_loads_split_and_validates_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_path = tmp_path / "styles.jsonl"
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    dataset = [
        {"text": "req 0", "style": "monochrome"},
        {"text": "req 1", "style": "sepia"},
        {"text": "req 2", "style": "vignette"},
        {"text": "req 3", "style": "default"},
    ]
    data_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in dataset) + "\n",
        encoding="utf-8",
    )
    (run_dir / "splits.json").write_text(
        json.dumps({"train": [0, 1], "validation": [2], "test": [3]}),
        encoding="utf-8",
    )

    monkeypatch.setattr(evaluate_styles, "DATA_PATH", data_path)
    monkeypatch.setattr(evaluate_styles, "RUN_DIR", run_dir)

    test_rows = evaluate_styles.read_test_rows()
    assert test_rows == [{"row_index": 3, "text": "req 3", "style": "default"}]

    # Broken splits (missing index 2) must raise ValueError
    (run_dir / "splits.json").write_text(
        json.dumps({"train": [0, 1], "validation": [], "test": [3]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="do not match"):
        evaluate_styles.read_test_rows()
