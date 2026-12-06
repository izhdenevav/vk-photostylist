import importlib
import logging
import time

import cv2
import numpy as np

from vk_photostylist.infer.styles import Style
from vk_photostylist.styles.base import BaseStyle

logger = logging.getLogger(__name__)

MAX_SIDE = 1280
JPEG_QUALITY = 95


class StyleError(Exception):
    """Ошибка применения стиля."""


# значение стиля -> имя модуля -> имя класса
STYLE_MODULES = {
    "monochrome": ("monochrome", "Monochrome"),
    "sepia": ("sepia", "Sepia"),
    "contrast": ("contrast", "Contrast"),
    "film_grain": ("film_grain", "FilmGrain"),
    "vignette": ("vignette", "Vignette"),
    "cool_tone": ("cool_tone", "CoolTone"),
    "warm_tone": ("warm_tone", "WarmTone"),
    "sharpen": ("sharpen", "Sharpen"),
    "soft_focus": ("soft_focus", "SoftFocus"),
    "pixelate": ("pixelate", "Pixelate"),
}


def _to_ndarray(image) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image

    return np.asarray(image)


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    if image.ndim == 3 and image.shape[2] == 3:
        return image

    raise StyleError(f"Неподдерживаемый формат изображения: shape={image.shape}")


def _limit_size(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    max_dimension = max(height, width)

    if max_dimension <= MAX_SIDE:
        return image

    scale = MAX_SIDE / max_dimension

    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


def _load_style(style: str) -> BaseStyle:
    if style not in STYLE_MODULES:
        raise StyleError(f"Неизвестный стиль: {style}")

    module_name, class_name = STYLE_MODULES[style]

    full_module_name = f"vk_photostylist.styles.{module_name}"

    logger.info(
        "[IMPORT] Загружаем модуль %s, класс %s",
        full_module_name,
        class_name,
    )

    try:
        module = importlib.import_module(full_module_name)

        style_class = getattr(module, class_name, None)

        if style_class is None:
            raise StyleError(f"В модуле {module_name} отсутствует класс {class_name}")

        if not isinstance(style_class, type):
            raise StyleError(f"{class_name} должен быть классом")

        if not issubclass(style_class, BaseStyle):
            raise StyleError(f"{class_name} должен наследоваться от BaseStyle")

        style_instance = style_class()

        if not callable(style_instance):
            raise StyleError(f"Экземпляр {class_name} не поддерживает вызов")

        logger.info("[IMPORT SUCCESS] Стиль %s загружен", style)

        return style_instance

    except Exception:
        logger.exception(
            "[IMPORT ERROR] Не удалось загрузить стиль: %s",
            style,
        )
        raise


def apply_style(image: bytes, style: str) -> bytes:
    started_at = time.perf_counter()

    logger.info("[START] Применение стиля: %s", style)

    try:
        if isinstance(style, Style):
            style = style.value

        if style == "default":
            logger.info("[DEFAULT] Возвращаем исходное изображение")
            return image

        if not isinstance(image, bytes):
            raise StyleError(f"Ожидались bytes изображения, получено: {type(image)}")

        logger.info("[DECODE] Декодируем изображение")

        image_array = np.frombuffer(image, dtype=np.uint8)
        decoded = cv2.imdecode(image_array, cv2.IMREAD_UNCHANGED)

        if decoded is None:
            raise StyleError("Не удалось декодировать изображение")

        decoded = _ensure_bgr(decoded)
        decoded = _limit_size(decoded)

        logger.info(
            "[DECODE SUCCESS] Размер изображения: %s",
            decoded.shape,
        )

        style_instance = _load_style(style)

        logger.info("[PROCESS] Вызываем стиль %s", style)

        processed = style_instance(decoded)

        if processed is None:
            raise StyleError(f"Стиль {style} вернул None")

        processed = _to_ndarray(processed)
        processed = _ensure_bgr(processed)

        if processed.dtype != np.uint8:
            processed = np.clip(processed, 0, 255).astype(np.uint8)

        logger.info(
            "[PROCESS SUCCESS] Результат: shape=%s, dtype=%s",
            processed.shape,
            processed.dtype,
        )

        logger.info("[ENCODE] Кодируем JPEG")

        success, encoded = cv2.imencode(
            ".jpg",
            processed,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )

        if not success:
            raise StyleError("Не удалось закодировать результат в JPEG")

        result = encoded.tobytes()

        logger.info(
            "[SUCCESS] Стиль %s применён. Размер результата: %d байт",
            style,
            len(result),
        )

        return result

    except Exception:
        logger.exception("[ERROR] Ошибка применения стиля %s", style)
        raise

    finally:
        logger.info(
            "[FINISH] Время обработки: %.3f сек.",
            time.perf_counter() - started_at,
        )
