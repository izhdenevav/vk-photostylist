import numpy as np

from vk_photostylist.cv2_modules import AddWeighted, Transform
from vk_photostylist.styles.base import BaseStyle

SEPIA_MATRIX = np.array(
    [
        [0.131, 0.534, 0.272],
        [0.168, 0.686, 0.349],
        [0.189, 0.769, 0.393],
    ],
    dtype=np.float32,
)


class Sepia(BaseStyle):
    def __init__(self):
        self._transformer = Transform()
        self._blender = AddWeighted()

    def __call__(self, image: np.ndarray, strength: float = 1.0):
        strength = float(np.clip(strength, 0.0, 1.0))

        sepia_image = self._transformer(image, SEPIA_MATRIX)

        if strength < 1.0:
            sepia_image = self._blender(image, sepia_image, 1.0 - strength, strength)

        return self._to_ndarray(sepia_image)
