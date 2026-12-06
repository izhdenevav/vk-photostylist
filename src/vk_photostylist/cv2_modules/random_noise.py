from typing import override

import cv2
import numpy as np

from vk_photostylist.cv2_modules.base import BaseModule


class RandomNoise(BaseModule):
    @override
    def __call__(
        self,
        image: np.ndarray | cv2.UMat,
        mean: float = 128.0,
        std: float = 12.0,
        seed: int | None = None,
    ):
        image = super().__call__(image)
        image_np = image.get() if isinstance(image, cv2.UMat) else image

        noise = np.full(image_np.shape[:2], mean, dtype=np.uint8)
        noise = super().__call__(noise)

        if seed is not None:
            cv2.setRNGSeed(seed)

        cv2.randn(noise, mean, std)

        return noise
