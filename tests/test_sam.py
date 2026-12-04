from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from vk_photostylist.sam import SAMInference
from vk_photostylist.sam.inference.base import BaseInferenceEngine
from vk_photostylist.sam.inference.onnx import ONNXInferenceEngine


class _DummyEngine(BaseInferenceEngine):
    def __call__(self, data: np.ndarray):
        return data


@pytest.mark.parametrize(
    [
        "backend",
        "model_path",
    ],
    [
        ("ONNX", "mobilesam_int8"),
        ("TensorRT", "mobilesam_int8"),
    ],
    indirect=["model_path"],
)
def test_sam(
    images_path: Path,
    save_images: bool,
    model_path: tuple[Path, Path],
    backend: str,
):
    encoder_path, decoder_path = model_path

    sam = SAMInference(
        encoder_path=encoder_path,
        decoder_path=decoder_path,
        backend=backend,
    )

    input_image = cv2.imread(images_path / "car.jpg", cv2.IMREAD_UNCHANGED)
    assert input_image is not None

    point_coords = [(370, 250), (200, 200)]
    point_labels = [1, 1]

    raw_mask = sam(
        image=input_image,
        point_coords=point_coords,
        point_labels=point_labels,
    )

    assert isinstance(raw_mask, np.ndarray)
    assert raw_mask.dtype == np.uint8
    assert raw_mask.shape == input_image.shape[:-1]
    assert set(np.unique(raw_mask)).issubset({0, 255})
    assert np.any(raw_mask == 255)
    assert np.any(raw_mask == 0)

    out = raw_mask.astype(bool)

    mask_color = np.array([255, 0, 255], dtype=np.uint8)
    alpha = 0.5

    overlay = input_image.copy()
    overlay[out] = alpha * mask_color + (1 - alpha) * overlay[out]

    if save_images:
        cv2.imwrite(f"sam_{backend}_{encoder_path.parent.name}_test.jpg", overlay)


def test_sam_unsupported_backend_raises():
    with pytest.raises(ValueError, match="unsupported backend"):
        SAMInference("enc.onnx", "dec.onnx", backend="UNKNOWN")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("orig_h", "orig_w", "expected_new_h", "expected_new_w", "expected_scale"),
    [
        (512, 1024, 512, 1024, 1.0),
        (256, 512, 512, 1024, 2.0),
        (800, 400, 1024, 512, 1.28),
    ],
)
def test_base_engine_preprocess_image(
    orig_h: int,
    orig_w: int,
    expected_new_h: int,
    expected_new_w: int,
    expected_scale: float,
):
    engine = _DummyEngine("enc.onnx", "dec.onnx")
    image = np.full((orig_h, orig_w, 3), 100, dtype=np.uint8)

    tensor, orig_size, new_size, scale = engine._preprocess_image(image)

    assert tensor.shape == (1024, 1024, 3)
    assert tensor.dtype == np.float32
    assert orig_size == (orig_h, orig_w)
    assert new_size == (expected_new_h, expected_new_w)
    assert scale == pytest.approx(expected_scale)

    # Padded area starts at 0 before normalization -> (0 - mean) / std
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    expected_pad = (0.0 - mean) / std
    if expected_new_h < 1024:
        assert np.allclose(tensor[expected_new_h:, :, :], expected_pad, atol=1e-5)
    if expected_new_w < 1024:
        assert np.allclose(tensor[:, expected_new_w:, :], expected_pad, atol=1e-5)


def test_base_engine_postprocess_selects_best_iou_mask():
    engine = _DummyEngine("enc.onnx", "dec.onnx")
    masks = np.full((1, 3, 1024, 1024), -1.0, dtype=np.float32)
    # Best mask is index 1: positive in top-left quadrant of active region (512x1024)
    masks[0, 1, :256, :512] = 2.0
    iou_predictions = np.array([[0.2, 0.95, 0.4]], dtype=np.float32)

    binary = engine._postprocess_result(
        masks=masks,
        iou_predictions=iou_predictions,
        orig_size=(100, 200),
        new_size=(512, 1024),
    )

    assert binary.dtype == np.uint8
    assert binary.shape == (100, 200)
    assert set(np.unique(binary)).issubset({0, 255})
    assert binary[10, 10] == 255
    assert binary[90, 190] == 0


def test_onnx_engine_pipeline_mocked():
    encoder_session = MagicMock()
    encoder_session.get_inputs.return_value = [SimpleNamespace(name="input_image")]
    encoder_session.get_outputs.return_value = [
        SimpleNamespace(name="image_embeddings")
    ]
    encoder_session.get_providers.return_value = ["CPUExecutionProvider"]
    encoder_session.run.return_value = [np.zeros((1, 256, 64, 64), dtype=np.float32)]

    decoder_input_names = [
        "image_embeddings",
        "point_coords",
        "point_labels",
        "mask_input",
        "has_mask_input",
        "orig_im_size",
    ]
    decoder_session = MagicMock()
    decoder_session.get_inputs.return_value = [
        SimpleNamespace(name=name) for name in decoder_input_names
    ]
    decoder_session.get_outputs.return_value = [
        SimpleNamespace(name="masks"),
        SimpleNamespace(name="iou_predictions"),
        SimpleNamespace(name="low_res_masks"),
    ]
    decoder_session.get_providers.return_value = ["CPUExecutionProvider"]

    fake_masks = np.full((1, 1, 1024, 1024), -1.0, dtype=np.float32)
    fake_masks[0, 0, :512, :512] = 1.0
    fake_iou = np.array([[0.9]], dtype=np.float32)
    fake_low_res = np.zeros((1, 1, 256, 256), dtype=np.float32)
    decoder_session.run.return_value = [fake_masks, fake_iou, fake_low_res]

    with patch(
        "vk_photostylist.sam.inference.onnx.ort.InferenceSession",
        side_effect=[encoder_session, decoder_session],
    ):
        engine = ONNXInferenceEngine("enc.onnx", "dec.onnx")
        image = np.zeros((256, 512, 3), dtype=np.uint8)
        coords = [(100, 50)]
        labels = [1]

        result = engine(image, coords, labels)

    assert result.dtype == np.uint8
    assert result.shape == (256, 512)
    assert set(np.unique(result)).issubset({0, 255})
    assert result[10, 10] == 255
    assert result[200, 450] == 0
    # Input lists must not be mutated in-place
    assert coords == [(100, 50)]
    assert labels == [1]

    _, decoder_feed = decoder_session.run.call_args.args
    assert decoder_feed["point_coords"].shape == (1, 2, 2)
    assert np.allclose(decoder_feed["point_coords"][0, 0], [200.0, 100.0])
    assert np.allclose(decoder_feed["point_coords"][0, 1], [0.0, 0.0])
    assert np.array_equal(
        decoder_feed["point_labels"], np.array([[1.0, -1.0]], dtype=np.float32)
    )
    assert np.array_equal(
        decoder_feed["orig_im_size"], np.array([256.0, 512.0], dtype=np.float32)
    )
