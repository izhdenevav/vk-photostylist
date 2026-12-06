from typing import override

import cv2
import numpy as np

from vk_photostylist.cv2_modules.base import BaseModule


class AddWeighted(BaseModule):
    @override
    def __call__(
        self,
        image1: np.ndarray | cv2.UMat,
        image2: np.ndarray | cv2.UMat,
        alpha: float,
        beta: float,
        gamma: float = 0.0,
    ):
        image1 = super().__call__(image1)
        image2 = super().__call__(image2)

        return cv2.addWeighted(image1, alpha, image2, beta, gamma)
