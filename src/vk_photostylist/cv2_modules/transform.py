from typing import override

import cv2
import numpy as np

from vk_photostylist.cv2_modules.base import BaseModule


class Transform(BaseModule):
    @override
    def __call__(
        self,
        image: np.ndarray | cv2.UMat,
        matrix: np.ndarray,
    ):
        image = super().__call__(image)

        return cv2.transform(image, matrix)
