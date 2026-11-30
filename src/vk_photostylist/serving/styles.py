import functools
import logging
import os
from pathlib import Path

import cv2
import numpy as np

from vk_photostylist.cv2_modules import (
    BackgroundBlur,
    BackgroundRemove,
    ColorConversion,
    GaussianBlur,
    Inv,
)

logger = logging.getLogger(__name__)

MAX_SIDE = 1280
JPEG_QUALITY = 95
BLUR_KERNEL_SIZE = 21


class StyleError(Exception):
    """Ошибка, текст которой можно показать пользователю"""


def _to_ndarray(image: np.ndarray | cv2.UMat) -> np.ndarray:
    return image.get() if isinstance(image, cv2.UMat) else image


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def _limit_size(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale >= 1:
        return image
    return cv2.resize(
        image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )


_color = ColorConversion()
_inv = Inv()
_blur = GaussianBlur(BLUR_KERNEL_SIZE)


def _sam_config() -> tuple[Path, Path, str]:
    encoder = Path(
        os.getenv(
            "SAM_ENCODER_PATH", "models/mobilesam_int8/mobile_sam.encoder.quant.onnx"
        )
    )
    decoder = Path(
        os.getenv(
            "SAM_DECODER_PATH",
            "models/mobilesam_int8/sam_vit_h_4b8939.decoder.quant.onnx",
        )
    )
    backend = os.getenv("SAM_BACKEND", "ONNX")

    for path in (encoder, decoder):
        if not path.exists():
            raise FileNotFoundError(f"Не найдена модель SAM: {path.resolve()}")
    return encoder, decoder, backend


@functools.cache
def _bg_blur_module() -> BackgroundBlur:
    """Создаётся при первом запросе размытия фона, а не при старте бота."""
    encoder, decoder, backend = _sam_config()
    logger.info("Загружаю SAM для bg_blur")
    return BackgroundBlur(encoder, decoder, backend, kernel_size=BLUR_KERNEL_SIZE)


@functools.cache
def _bg_remove_module() -> BackgroundRemove:
    encoder, decoder, backend = _sam_config()
    logger.info("Загружаю SAM для bg_remove")
    return BackgroundRemove(encoder, decoder, backend)


def monochrome(image: np.ndarray) -> np.ndarray:
    gray = _to_ndarray(_color(image, "BGR", "GRAY"))
    return _to_ndarray(_color(gray, "GRAY", "BGR"))


def negative(image: np.ndarray) -> np.ndarray:
    return _to_ndarray(_inv(image))


def blur(image: np.ndarray) -> np.ndarray:
    return _to_ndarray(_blur(image))


def bg_blur(image: np.ndarray) -> np.ndarray:
    return _to_ndarray(_bg_blur_module()(image))


def bg_remove(image: np.ndarray) -> np.ndarray:
    return _to_ndarray(_bg_remove_module()(image))


def sepia(image: np.ndarray) -> np.ndarray:
    kernel = np.array(
        [
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189],
        ]
    )
    return cv2.transform(image, kernel)


def contrast(image: np.ndarray) -> np.ndarray:
    return cv2.convertScaleAbs(image, alpha=1.5, beta=0)


def film_grain(image: np.ndarray) -> np.ndarray:
    noise = np.random.normal(0, 15, image.shape).astype(np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def vignette(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    kernel_x = cv2.getGaussianKernel(w, w / 2)
    kernel_y = cv2.getGaussianKernel(h, h / 2)
    mask = kernel_y @ kernel_x.T
    mask = mask / mask.max()
    mask = 0.4 + 0.6 * mask
    return np.clip(image.astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)


def cool_tone(image: np.ndarray) -> np.ndarray:
    result = image.astype(np.float32)
    result[:, :, 0] *= 1.15
    result[:, :, 2] *= 0.9
    return np.clip(result, 0, 255).astype(np.uint8)


def warm_tone(image: np.ndarray) -> np.ndarray:
    result = image.astype(np.float32)
    result[:, :, 0] *= 0.9
    result[:, :, 2] *= 1.15
    return np.clip(result, 0, 255).astype(np.uint8)


def sharpen(image: np.ndarray) -> np.ndarray:
    kernel = np.array(
        [
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0],
        ]
    )
    return cv2.filter2D(image, -1, kernel)


def soft_focus(image: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), 5)
    return cv2.addWeighted(image, 0.65, blurred, 0.35, 0)


def pixelate(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, w // 20), max(1, h // 20)))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


STYLES = {
    "monochrome": monochrome,
    "sepia": sepia,
    "contrast": contrast,
    "film_grain": film_grain,
    "vignette": vignette,
    "cool_tone": cool_tone,
    "warm_tone": warm_tone,
    "sharpen": sharpen,
    "soft_focus": soft_focus,
    "pixelate": pixelate,
}


def apply_style(image: bytes, style: str) -> bytes:
    if style == "default":
        raise StyleError("Не удалось определить подходящий стиль обработки")

    if style not in STYLES:
        raise StyleError(f"Неизвестный стиль: {style}")

    array = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)

    if array is None:
        raise StyleError("Не удалось прочитать изображение")

    array = _limit_size(array)
    result = _ensure_bgr(_to_ndarray(STYLES[style](array)))

    ok, encoded = cv2.imencode(
        ".jpg",
        result,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
    )

    if not ok:
        raise RuntimeError("Не удалось закодировать результат в JPEG")

    return encoded.tobytes()
