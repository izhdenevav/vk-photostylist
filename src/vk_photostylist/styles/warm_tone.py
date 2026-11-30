import numpy as np

from vk_photostylist.cv2_modules import Transform
from vk_photostylist.styles.base import BaseStyle


class WarmTone(BaseStyle):
    def __init__(self):
        self._transformer = Transform()

    def __call__(self, image: np.ndarray, strength: float = 1.0):
        strength = float(np.clip(strength, 0.0, 2.0))
        matrix = np.diag(
            [
                1.0 - 0.08 * strength,
                1.0,
                1.0 + 0.08 * strength,
            ]
        ).astype(np.float32)

        result = self._transformer(image, matrix)

        return self._to_ndarray(result)
