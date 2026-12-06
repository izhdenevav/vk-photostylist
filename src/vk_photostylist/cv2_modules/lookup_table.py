from typing import override

import cv2
import numpy as np

from vk_photostylist.cv2_modules.base import BaseModule


class LookupTable(BaseModule):
    @override
    def __call__(
        self,
        image: np.ndarray | cv2.UMat,
        table: np.ndarray | cv2.UMat,
    ):
        image = super().__call__(image)
        table = super().__call__(table)

        return cv2.LUT(image, table)
