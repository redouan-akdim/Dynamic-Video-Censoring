# detectors/face_detector.py
from typing import List, Tuple

import numpy as np
from ultralytics import YOLO

from .base import BaseDetector, Box


class FaceDetector(BaseDetector):
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",       # "cpu" if no GPU available
        conf_thres: float = 0.4,
    ):
        """
        YOLO-based face detection model.

        model_path: Path to the YOLO weights (.pt)
        device: "cuda" or "cpu"
        conf_thres: Confidence threshold for detections
        """

        self.model = YOLO("models/best.pt")
        self.device = device
        self.conf_thres = conf_thres

    def detect(self, frame: np.ndarray) -> List[Box]:
        """
        Input: BGR-Frame (OpenCV)
        Output: List of (x1, y1, x2, y2) Bounding Boxes
        """
        # YOLO Prediction
        results = self.model.predict(
            frame,
            device=self.device,
            verbose=False,
        )

        if len(results) == 0:
            return []

        result = results[0]
        boxes_out: List[Box] = []

        # result.boxes contains all Detections
        # Every box has .xyxy, .conf, .cls
        for box in result.boxes:
            conf = float(box.conf[0])
            if conf < self.conf_thres:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes_out.append((int(x1), int(y1), int(x2), int(y2)))

        return boxes_out
