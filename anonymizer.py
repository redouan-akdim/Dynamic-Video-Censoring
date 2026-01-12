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

def blacken_regions(
    frame: np.ndarray,
    boxes: List[Box],
    color=(0, 0, 0),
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

        output[y1:y2, x1:x2] = color

    return output

def mosaic_regions(
    frame: np.ndarray,
    boxes: List[Box],
    block_size: int = 10,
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

        # Downscale
        roi_h, roi_w = roi.shape[:2]
        small_w = max(1, roi_w // block_size)
        small_h = max(1, roi_h // block_size)

        small = cv2.resize(
            roi,
            (small_w, small_h),
            interpolation=cv2.INTER_LINEAR,
        )

        # Upscale (pixelated)
        mosaic = cv2.resize(
            small,
            (roi_w, roi_h),
            interpolation=cv2.INTER_NEAREST,
        )

        output[y1:y2, x1:x2] = mosaic

    return output
