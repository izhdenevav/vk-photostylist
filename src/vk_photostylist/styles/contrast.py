import numpy as np

from vk_photostylist.cv2_modules import LookupTable
from vk_photostylist.styles.base import BaseStyle


class Contrast(BaseStyle):
    def __init__(self):
        self._lut = LookupTable()

    def __call__(self, image: np.ndarray, strength: float = 1.3):
        levels = np.arange(256, dtype=np.float32)
        table = np.clip((levels - 127.5) * strength + 127.5, 0, 255).astype(np.uint8)
        table = table.reshape(256, 1)

        result = self._lut(image, table)

        return self._to_ndarray(result)
