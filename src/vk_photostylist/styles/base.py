import numpy as np

from abc import ABC
from abc import abstractmethod


class BaseStyle(ABC):
    @abstractmethod
    def __call__(self, image: np.ndarray, **kwargs):
        raise NotImplementedError("__call__ is not implemented for BaseStyle class")
