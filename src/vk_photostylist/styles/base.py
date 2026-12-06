from abc import ABC, abstractmethod

import cv2
import numpy as np


class BaseStyle(ABC):
    @abstractmethod
    def __call__(self, image: np.ndarray, **kwargs):
        raise NotImplementedError("__call__ is not implemented for BaseStyle class")

    @staticmethod
    def _to_ndarray(image: np.ndarray | cv2.UMat) -> np.ndarray:
        return image.get() if isinstance(image, cv2.UMat) else image
