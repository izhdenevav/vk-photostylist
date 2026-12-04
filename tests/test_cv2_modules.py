from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from vk_photostylist.cv2_modules import (
    Add,
    BackgroundBlur,
    BackgroundRemove,
    BaseModule,
    ColorConversion,
    GaussianBlur,
    Inv,
)
from vk_photostylist.cv2_modules.foreground_mask import ForegroundMask


def _to_ndarray(image: np.ndarray | cv2.UMat) -> np.ndarray:
    return image.get() if isinstance(image, cv2.UMat) else image


@pytest.mark.parametrize(
    "model_path",
    ["mobilesam_int8"],
    indirect=True,
)
def test_foreground_mask_finder(images_path: Path, model_path: tuple[Path, Path]):
    input_image = cv2.imread(images_path / "car.jpg", cv2.IMREAD_UNCHANGED)
    assert input_image is not None

    encoder_path, decoder_path = model_path

    foreground_mask_finder = ForegroundMask(
        encoder_path=encoder_path,
        decoder_path=decoder_path,
        backend="ONNX",
    )

    result = _to_ndarray(foreground_mask_finder(input_image))

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == input_image.shape[:2]
    assert set(np.unique(result)).issubset({0, 255})
    assert 0 < np.count_nonzero(result) < result.size


@pytest.mark.parametrize(
    [
        "model_path",
        "image_name",
    ],
    [
        ("mobilesam_int8", "car.jpg"),
        ("mobilesam_int8", "cat.jpg"),
    ],
    indirect=["model_path"],
)
def test_background_blur(
    images_path: Path,
    model_path: tuple[Path, Path],
    save_images: bool,
    image_name: str,
):
    input_image = cv2.imread(images_path / image_name, cv2.IMREAD_UNCHANGED)
    assert input_image is not None

    encoder_path, decoder_path = model_path

    blurrer = BackgroundBlur(
        encoder_path=encoder_path,
        decoder_path=decoder_path,
        backend="ONNX",
        kernel_size=5,
    )

    result = blurrer(input_image)

    if save_images:
        cv2.imwrite(f"background_blur_{Path(image_name).stem}_test.jpg", result)

    result = _to_ndarray(result)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == input_image.shape
    assert not np.array_equal(result, input_image)


@pytest.mark.parametrize(
    [
        "model_path",
        "image_name",
    ],
    [
        ("mobilesam_int8", "car.jpg"),
        ("mobilesam_int8", "cat.jpg"),
    ],
    indirect=["model_path"],
)
def test_background_remove(
    images_path: Path,
    model_path: tuple[Path, Path],
    save_images: bool,
    image_name: str,
):
    input_image = cv2.imread(images_path / image_name, cv2.IMREAD_UNCHANGED)
    assert input_image is not None

    encoder_path, decoder_path = model_path

    background_remover = BackgroundRemove(
        encoder_path=encoder_path,
        decoder_path=decoder_path,
        backend="ONNX",
    )

    result = background_remover(input_image)

    if save_images:
        cv2.imwrite(f"background_remove_{image_name}_test.jpg", result)

    result = _to_ndarray(result)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == input_image.shape
    assert np.all(result[50, 50] == 0)
    assert np.any(result > 0)
    fg_pixels = np.any(result > 0, axis=-1)
    assert np.array_equal(result[fg_pixels], input_image[fg_pixels])


@pytest.mark.parametrize(
    "image_name",
    [
        "car.jpg",
        "cat.jpg",
    ],
)
def test_color_conversion(images_path: Path, save_images: bool, image_name: str):
    input_image = cv2.imread(images_path / image_name, cv2.IMREAD_UNCHANGED)
    assert input_image is not None

    color_converter = ColorConversion()

    result = color_converter(input_image, "RGB", "GRAY")

    if save_images:
        cv2.imwrite(f"color_conversion_{image_name}_test.jpg", result)

    result = _to_ndarray(result)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.ndim == 2
    assert result.shape == input_image.shape[:2]


@pytest.mark.parametrize(
    "image_name",
    [
        "car.jpg",
        "cat.jpg",
    ],
)
def test_gaussian_blur(images_path: Path, save_images: bool, image_name: str):
    input_image = cv2.imread(images_path / image_name, cv2.IMREAD_UNCHANGED)
    assert input_image is not None

    blurrer = GaussianBlur(kernel_size=5)

    result = blurrer(input_image)

    if save_images:
        cv2.imwrite(f"gaussian_blur_{image_name}_test.jpg", result)

    result = _to_ndarray(result)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == input_image.shape
    assert not np.array_equal(result, input_image)
    assert (
        cv2.Laplacian(result, cv2.CV_64F).var()
        < cv2.Laplacian(input_image, cv2.CV_64F).var()
    )


def test_base_module_is_abstract():
    with pytest.raises(TypeError):
        BaseModule()


def test_add_module():
    img1 = np.full((16, 16, 3), 200, dtype=np.uint8)
    img2 = np.full((16, 16, 3), 100, dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[:8, :8] = 255

    adder = Add()

    full_sum = _to_ndarray(adder(img1, img2))
    assert full_sum.dtype == np.uint8
    assert full_sum.shape == img1.shape
    assert np.all(full_sum == 255)

    masked_sum = _to_ndarray(adder(img1, img2, mask=mask))
    assert masked_sum.shape == img1.shape
    assert np.all(masked_sum[:8, :8] == 255)
    assert np.all(masked_sum[8:, 8:] == 0)


def test_inv_module():
    img = np.full((16, 16, 3), (0, 100, 255), dtype=np.uint8)
    img[:, 8:] = (50, 150, 200)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[:, :8] = 255

    inverter = Inv()

    inverted = _to_ndarray(inverter(img))
    assert inverted.dtype == np.uint8
    assert inverted.shape == img.shape
    assert np.array_equal(inverted, 255 - img)

    double_inverted = _to_ndarray(inverter(inverted))
    assert np.array_equal(double_inverted, img)

    masked = _to_ndarray(inverter(img, mask=mask))
    assert np.array_equal(masked[:, :8], 255 - img[:, :8])
    assert np.all(masked[:, 8:] == 0)


@pytest.mark.parametrize("image_name", ["car.jpg", "cat.jpg"])
def test_foreground_mask_naive_and_bbox(images_path: Path, image_name: str):
    input_image = cv2.imread(images_path / image_name, cv2.IMREAD_UNCHANGED)
    assert input_image is not None

    with patch(
        "vk_photostylist.cv2_modules.foreground_mask.SAMInference"
    ) as mock_sam_cls:
        mock_sam = MagicMock()
        expected_mask = np.zeros(input_image.shape[:2], dtype=np.uint8)
        expected_mask[10:50, 10:50] = 255
        mock_sam.return_value = expected_mask
        mock_sam_cls.return_value = mock_sam

        finder = ForegroundMask("enc.onnx", "dec.onnx", backend="ONNX")
        naive_mask = finder._find_mask_naive(input_image)

        assert naive_mask.dtype == np.uint8
        assert naive_mask.shape == input_image.shape[:2]
        assert set(np.unique(naive_mask)).issubset({0, 255})
        assert np.count_nonzero(naive_mask) > 0

        (x1, y1), (x2, y2) = finder._get_bbox_ltrb(naive_mask)
        h, w = input_image.shape[:2]
        assert 0 <= x1 < x2 <= w
        assert 0 <= y1 < y2 <= h

        result = finder(input_image)
        assert np.array_equal(result, expected_mask)
        mock_sam.assert_called_once()
        _, kwargs = mock_sam.call_args
        assert kwargs["point_labels"] == [2, 3]
        assert len(kwargs["point_coords"]) == 2


def test_background_blur_and_remove_preserve_foreground():
    # Checkerboard image so Gaussian blur noticeably alters background pixels
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[::2, ::2] = (255, 128, 64)
    image[1::2, 1::2] = (20, 200, 240)

    fg_mask = np.zeros((64, 64), dtype=np.uint8)
    fg_mask[16:48, 16:48] = 255
    bg_mask = fg_mask == 0
    fg_bool = fg_mask == 255

    with patch(
        "vk_photostylist.cv2_modules.background_blur.ForegroundMask"
    ) as mock_fg_cls:
        mock_fg_cls.return_value = MagicMock(return_value=fg_mask)
        blurrer = BackgroundBlur("enc.onnx", "dec.onnx", backend="ONNX", kernel_size=9)
        blurred = _to_ndarray(blurrer(image))

    assert blurred.dtype == np.uint8
    assert blurred.shape == image.shape
    assert np.array_equal(blurred[fg_bool], image[fg_bool])
    assert not np.array_equal(blurred[bg_mask], image[bg_mask])

    with patch(
        "vk_photostylist.cv2_modules.background_remove.ForegroundMask"
    ) as mock_fg_cls:
        mock_fg_cls.return_value = MagicMock(return_value=fg_mask)
        remover = BackgroundRemove("enc.onnx", "dec.onnx", backend="ONNX")
        removed = _to_ndarray(remover(image))

    assert removed.dtype == np.uint8
    assert removed.shape == image.shape
    assert np.array_equal(removed[fg_bool], image[fg_bool])
    assert np.all(removed[bg_mask] == 0)
