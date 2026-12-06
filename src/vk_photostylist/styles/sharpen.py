import numpy as np

from vk_photostylist.cv2_modules import AddWeighted, GaussianBlur
from vk_photostylist.styles.base import BaseStyle


class Sharpen(BaseStyle):
    def __init__(self):
        self._blurrer = GaussianBlur(kernel_size=5)
        self._blender = AddWeighted()

    def __call__(self, image: np.ndarray, amount: float = 0.8):
        amount = float(np.clip(amount, 0.0, 3.0))

        blurred_image = self._blurrer(image)
        result = self._blender(image, blurred_image, 1.0 + amount, -amount)

        return self._to_ndarray(result)
