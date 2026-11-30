from pathlib import Path

import cv2
import numpy as np
import pytest

from vk_photostylist.infer.styles import Style
from vk_photostylist.styles import STYLE_REGISTRY, apply_style


def _laplacian_variance(image: np.ndarray) -> float:
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray_image, cv2.CV_64F).var())


@pytest.fixture
def sample_image(images_path: Path) -> np.ndarray:
    return cv2.imread(images_path / "car.jpg", cv2.IMREAD_UNCHANGED)


@pytest.mark.parametrize(
    "style",
    [style.value for style in Style],
)
@pytest.mark.parametrize(
    "image_name",
    [
        "car.jpg",
        "cat.jpg",
    ],
)
def test_style_returns_valid_image(
    images_path: Path,
    save_images: bool,
    style: str,
    image_name: str,
):
    input_image = cv2.imread(images_path / image_name, cv2.IMREAD_UNCHANGED)

    result = apply_style(input_image, style)

    if save_images:
        cv2.imwrite(f"style_{style}_{Path(image_name).stem}_test.jpg", result)

    assert isinstance(result, np.ndarray)
    assert result.shape == input_image.shape
    assert result.dtype == np.uint8


def test_registry_contains_all_styles():
    assert set(STYLE_REGISTRY) == set(Style)


def test_default_style_is_identity(sample_image: np.ndarray):
    result = apply_style(sample_image, Style.DEFAULT)

    np.testing.assert_array_equal(result, sample_image)


def test_monochrome_makes_channels_equal(sample_image: np.ndarray):
    result = apply_style(sample_image, Style.MONOCHROME)

    blue, green, red = cv2.split(result)
    np.testing.assert_array_equal(blue, green)
    np.testing.assert_array_equal(green, red)


def test_sepia_creates_warm_brown_shade():
    input_image = np.full((32, 32, 3), 128, dtype=np.uint8)

    result = apply_style(input_image, Style.SEPIA)

    blue, green, red = result[0, 0]
    assert blue < green < red


def test_cool_tone_boosts_blue_channel():
    input_image = np.full((32, 32, 3), 128, dtype=np.uint8)

    result = apply_style(input_image, Style.COOL_TONE)

    blue, _, red = result[0, 0]
    assert blue > red


def test_warm_tone_boosts_red_channel():
    input_image = np.full((32, 32, 3), 128, dtype=np.uint8)

    result = apply_style(input_image, Style.WARM_TONE)

    blue, _, red = result[0, 0]
    assert red > blue


def test_contrast_increases_std():
    gradient = np.linspace(80, 160, 128, dtype=np.uint8)
    input_image = cv2.cvtColor(
        np.tile(gradient, (64, 1)),
        cv2.COLOR_GRAY2BGR,
    )

    result = apply_style(input_image, Style.CONTRAST)

    assert result.std() > input_image.std()


def test_vignette_darkens_corners():
    input_image = np.full((100, 120, 3), 255, dtype=np.uint8)

    result = apply_style(input_image, Style.VIGNETTE)

    corner_brightness = float(result[0, 0].mean())
    center_brightness = float(result[50, 60].mean())

    assert corner_brightness < center_brightness


def test_sharpen_increases_laplacian_variance(sample_image: np.ndarray):
    result = apply_style(sample_image, Style.SHARPEN)

    assert _laplacian_variance(result) > _laplacian_variance(sample_image)


def test_soft_focus_decreases_laplacian_variance(sample_image: np.ndarray):
    result = apply_style(sample_image, Style.SOFT_FOCUS)

    assert _laplacian_variance(result) < _laplacian_variance(sample_image)


def test_pixelate_creates_constant_blocks():
    input_image = np.random.default_rng(0).integers(
        0,
        256,
        (64, 64, 3),
        dtype=np.uint8,
    )

    result = apply_style(input_image, Style.PIXELATE, block_size=16)

    for y_idx in (0, 16, 32, 48):
        for x_idx in (0, 16, 32, 48):
            block = result[y_idx : y_idx + 16, x_idx : x_idx + 16]
            np.testing.assert_array_equal(
                block,
                np.full_like(block, block[0, 0]),
            )

    assert not np.array_equal(result, input_image)


def test_film_grain_is_deterministic_with_seed(sample_image: np.ndarray):
    first_result = apply_style(sample_image, Style.FILM_GRAIN, seed=1234)
    second_result = apply_style(sample_image, Style.FILM_GRAIN, seed=1234)
    other_result = apply_style(sample_image, Style.FILM_GRAIN, seed=4321)

    np.testing.assert_array_equal(first_result, second_result)
    assert not np.array_equal(first_result, other_result)


def test_unknown_style_raises(sample_image: np.ndarray):
    with pytest.raises(ValueError, match="Unknown style"):
        apply_style(sample_image, "unknown_style")
