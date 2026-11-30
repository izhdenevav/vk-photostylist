import numpy as np

from vk_photostylist.styles.base import BaseStyle


class Default(BaseStyle):
    def __call__(self, image: np.ndarray):
        return self._to_ndarray(image).copy()
