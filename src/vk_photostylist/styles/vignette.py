import numpy as np
import cv2

from vk_photostylist.styles.base import BaseStyle
from vk_photostylist.cv2_modules import ColorConversion


class Vignette(BaseStyle):
    def __call__(
        self,
        image: np.ndarray,
        radius: float = 0.8,
        strength: float = 0.5,
    ):
        def vingette(idx_x, idx_y, image_hw):
            x_rel = 2 * abs(idx_x / image_hw[1] - 0.5)
            y_rel = 2 * abs(idx_y / image_hw[0] - 0.5)

            return abs(strength * (x_rel ** 2 + y_rel ** 2) ** 0.5 - radius)


        img_hw = image.shape[:-1]

        hsv_img = ColorConversion()(
            image,
            "BGR",
            "HSV",
        )
        _, _, v = cv2.split(hsv_img)

        v = apply_vignette()
