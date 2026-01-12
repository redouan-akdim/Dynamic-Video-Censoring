# detectors/base.py
from abc import ABC, abstractmethod
from typing import List, Tuple
import numpy as np

Box = Tuple[int, int, int, int]


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Box]:
        pass
