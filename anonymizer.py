# anonymizer.py
import cv2
import numpy as np
from typing import List, Tuple

Box = Tuple[int, int, int, int]


def gaussian_blur_regions(
    frame: np.ndarray,
    boxes: List[Box],
    ksize=(51, 51),
) -> np.ndarray:
    output = frame.copy()
    h, w = frame.shape[:2]

    for (x1, y1, x2, y2) in boxes:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        roi = output[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        blurred = cv2.GaussianBlur(roi, ksize, 0)
        output[y1:y2, x1:x2] = blurred

    return output
