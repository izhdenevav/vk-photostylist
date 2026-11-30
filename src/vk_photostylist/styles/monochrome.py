import numpy as np

from vk_photostylist.cv2_modules import ColorConversion
from vk_photostylist.styles.base import BaseStyle


class Monochrome(BaseStyle):
    def __init__(self):
        self._converter = ColorConversion()

    def __call__(self, image: np.ndarray):
        gray_image = self._converter(image, "BGR", "GRAY")
        result = self._converter(gray_image, "GRAY", "BGR")

        return self._to_ndarray(result)
