import numpy as np

from vk_photostylist.cv2_modules import AddWeighted, ColorConversion, RandomNoise
from vk_photostylist.styles.base import BaseStyle


class FilmGrain(BaseStyle):
    def __init__(self):
        self._noise_generator = RandomNoise()
        self._gray_to_bgr = ColorConversion()
        self._blender = AddWeighted()

    def __call__(
        self,
        image: np.ndarray,
        intensity: float = 0.15,
        sigma: float = 12.0,
        seed: int | None = None,
    ):
        intensity = float(np.clip(intensity, 0.0, 1.0))

        noise = self._noise_generator(image, mean=128.0, std=sigma, seed=seed)
        noise = self._gray_to_bgr(noise, "GRAY", "BGR")

        result = self._blender(image, noise, 1.0, intensity, -128.0 * intensity)

        return self._to_ndarray(result)
