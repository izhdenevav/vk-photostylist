from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from vk_photostylist.infer.export_onnx import _CausalLMLogitsWrapper
from vk_photostylist.infer.export_tensorrt import (
    build_trtexec_command,
    export_to_tensorrt,
)
from vk_photostylist.infer.styles import Style
from vk_photostylist.infer.triton_client import TritonStyleClient

ROOT = Path(__file__).resolve().parents[1]


def test_causal_lm_logits_wrapper_forwards_logits():
    class _StubOutput:
        def __init__(self, logits: torch.Tensor) -> None:
            self.logits = logits

    class _StubModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask, use_cache=False, return_dict=True):
            assert use_cache is False
            assert return_dict is True
            batch, seq_len = input_ids.shape
            return _StubOutput(torch.ones((batch, seq_len, 16), dtype=torch.float32))

    wrapper = _CausalLMLogitsWrapper(_StubModel())
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    logits = wrapper(input_ids, attention_mask)
    assert logits.shape == (1, 3, 16)
    assert logits.dtype == torch.float32


def test_build_trtexec_command_includes_shapes_and_fp16():
    cmd = build_trtexec_command(
        onnx_path=Path("/tmp/model.onnx"),
        engine_path=Path("/tmp/model.engine"),
        fp16=True,
        min_seq_len=16,
        opt_seq_len=256,
        max_seq_len=1024,
    )
    assert cmd[0] == "trtexec"
    assert "--onnx=/tmp/model.onnx" in cmd
    assert "--saveEngine=/tmp/model.engine" in cmd
    assert "--fp16" in cmd
    assert "--optShapes=input_ids:1x256,attention_mask:1x256" in cmd


def test_export_to_tensorrt_raises_if_onnx_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="ONNX file not found"):
        export_to_tensorrt(
            onnx_path=tmp_path / "missing.onnx",
            engine_path=tmp_path / "out.engine",
        )


def test_triton_client_payload_and_response_parsing():
    client = TritonStyleClient(server_url="http://127.0.0.1:8000/")
    assert client.infer_url == "http://127.0.0.1:8000/v2/models/style_classifier/infer"

    payload = client.build_payload("сделай чб")
    assert payload["inputs"][0]["name"] == "TEXT"
    assert payload["inputs"][0]["data"] == ["сделай чб"]
    assert payload["outputs"] == [{"name": "STYLE"}]

    assert (
        client.parse_response({"outputs": [{"data": ["monochrome"]}]})
        is Style.MONOCHROME
    )
    assert client.parse_response({"outputs": [{"data": ["unknown"]}]}) is Style.DEFAULT
    assert client.parse_response({}) is Style.DEFAULT


def test_triton_client_classify_empty_and_http_call():
    client = TritonStyleClient()
    assert client.classify("   ") is Style.DEFAULT

    fake_response = MagicMock()
    fake_response.json.return_value = {"outputs": [{"data": ["vignette"]}]}
    with patch(
        "vk_photostylist.infer.triton_client.requests.post", return_value=fake_response
    ) as mock_post:
        result = client.classify("  добавь виньетку ")

    assert result is Style.VIGNETTE
    mock_post.assert_called_once()


def test_triton_model_repository_files_exist():
    repo_dir = ROOT / "triton" / "model_repository" / "style_classifier"
    config_text = (repo_dir / "config.pbtxt").read_text(encoding="utf-8")
    assert 'name: "style_classifier"' in config_text
    assert 'backend: "python"' in config_text
    assert 'name: "TEXT"' in config_text
    assert 'name: "STYLE"' in config_text
    assert (repo_dir / "1" / "model.py").is_file()
    assert (ROOT / "triton" / "Dockerfile.triton").is_file()
    assert (ROOT / "triton" / "docker-compose.yml").is_file()
