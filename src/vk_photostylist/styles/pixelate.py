import cv2
import numpy as np

from vk_photostylist.cv2_modules import Resize
from vk_photostylist.styles.base import BaseStyle


class Pixelate(BaseStyle):
    def __init__(self):
        self._resizer = Resize()

    def __call__(self, image: np.ndarray, block_size: int = 16):
        image_height, image_width = self._to_ndarray(image).shape[:2]
        block_size = max(int(block_size), 1)

        if block_size == 1:
            return self._to_ndarray(image).copy()

        small_size = (
            max(image_width // block_size, 1),
            max(image_height // block_size, 1),
        )

        small_image = self._resizer(image, small_size, interpolation=cv2.INTER_AREA)
        result = self._resizer(
            small_image,
            (image_width, image_height),
            interpolation=cv2.INTER_NEAREST,
        )

        return self._to_ndarray(result)
