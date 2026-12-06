from typing import override

import cv2
import numpy as np

from vk_photostylist.cv2_modules.base import BaseModule


class Multiply(BaseModule):
    @override
    def __call__(
        self,
        image1: np.ndarray | cv2.UMat,
        image2: np.ndarray | cv2.UMat,
        scale: float = 1.0,
    ):
        image1 = super().__call__(image1)
        image2 = super().__call__(image2)

        return cv2.multiply(image1, image2, scale=scale)
