from typing import override

import cv2
import numpy as np

from vk_photostylist.cv2_modules.base import BaseModule


class Resize(BaseModule):
    @override
    def __call__(
        self,
        image: np.ndarray | cv2.UMat,
        dsize: tuple[int, int],
        interpolation: int = cv2.INTER_LINEAR,
    ):
        image = super().__call__(image)

        return cv2.resize(image, dsize, interpolation=interpolation)
