import numpy as np

from vk_photostylist.cv2_modules import ColorConversion, Multiply
from vk_photostylist.styles.base import BaseStyle


class Vignette(BaseStyle):
    def __init__(self):
        self._gray_to_bgr = ColorConversion()
        self._multiplier = Multiply()

    @staticmethod
    def _build_mask(
        image_height: int,
        image_width: int,
        radius: float,
        strength: float,
    ) -> np.ndarray:
        radius = float(np.clip(radius, 0.0, 0.99))
        strength = float(np.clip(strength, 0.0, 1.0))

        y_idx, x_idx = np.mgrid[0:image_height, 0:image_width].astype(np.float32)
        center_x = max((image_width - 1) / 2.0, 1.0)
        center_y = max((image_height - 1) / 2.0, 1.0)

        distance = np.sqrt(
            ((x_idx - center_x) / center_x) ** 2 + ((y_idx - center_y) / center_y) ** 2
        )
        distance /= np.sqrt(2.0)

        falloff = np.clip((distance - radius) / (1.0 - radius), 0.0, 1.0)
        alpha = np.clip(1.0 - strength * falloff**2, 0.0, 1.0)

        return np.round(alpha * 255.0).astype(np.uint8)

    def __call__(
        self,
        image: np.ndarray,
        radius: float = 0.8,
        strength: float = 0.5,
    ):
        image_height, image_width = self._to_ndarray(image).shape[:2]

        mask = self._build_mask(image_height, image_width, radius, strength)
        mask = self._gray_to_bgr(mask, "GRAY", "BGR")

        result = self._multiplier(image, mask, scale=1.0 / 255.0)

        return self._to_ndarray(result)
