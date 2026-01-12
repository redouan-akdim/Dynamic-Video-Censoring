# detectors/plate_detector.py
from __future__ import annotations

from typing import List, Optional

import numpy as np

from ultralytics import YOLO

from .base import BaseDetector, Box


class PlateDetector(BaseDetector):
    """
    YOLO-based license plate detector.

    Expects a YOLO model that detects license plates.
    Output: List of (x1, y1, x2, y2) in the pixel coordinate system.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "auto",            # "auto" | "cpu" | "cuda" | "0"
        conf_thres: float = 0.35,
        iou_thres: float = 0.5,
        plate_class_ids: Optional[List[int]] = None,
    ):
        """
        model_path: Path to the YOLO weights (.pt)
        device:
          - "auto": uses CUDA if available, else CPU
          - "cpu" / "cuda" / "0" (GPU 0) / "0,1" (multi-gpu)
        conf_thres: confidence threshold
        iou_thres: IoU für NMS
        plate_class_ids:
          - None: takes all Detections (useful, if model has only "plate")
          - List of class IDs: filter these classes
        """
        self.model = YOLO(model_path)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.plate_class_ids = plate_class_ids

        # Device-Handling
        if device == "auto":
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                self.device = "cpu"
        else:
            self.device = device

    def detect(self, frame: np.ndarray) -> List[Box]:
        """
        Input: BGR Frame (OpenCV)
        Output: List[Box] as int pixel coordinates
        """
        results = self.model.predict(
            frame,
            device=self.device,
            conf=self.conf_thres,
            iou=self.iou_thres,
            verbose=False,
        )

        if not results:
            return []

        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return []

        boxes_out: List[Box] = []

        for b in r0.boxes:
            conf = float(b.conf[0])
            if conf < self.conf_thres:
                continue

            # class filter optional
            if self.plate_class_ids is not None:
                cls_id = int(b.cls[0])
                if cls_id not in self.plate_class_ids:
                    continue

            x1, y1, x2, y2 = b.xyxy[0].tolist()
            boxes_out.append((int(x1), int(y1), int(x2), int(y2)))

        return boxes_out
