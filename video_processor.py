# video_processor.py
import cv2
from typing import Optional, Callable

from anonymizer import gaussian_blur_regions, blacken_regions, mosaic_regions
from detectors.face_detector import FaceDetector
from detectors.plate_detector import PlateDetector


class VideoProcessor:
    def __init__(
        self,
        face_detector: Optional[FaceDetector] = None,
        plate_detector: Optional[PlateDetector] = None,
    ):
        self.face_detector = face_detector
        self.plate_detector = plate_detector

    def process(
        self,
        input_path: str,
        output_path: str,
        blur_faces: bool = True,
        blur_plates: bool = True,
        filter: str = "Gauß Filter",
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ):
        """
        Process a video file with anonymization.
        input_path: Path to the input video file
        output_path: Path to the output video file
        blur_faces: Whether to blur faces
        blur_plates: Whether to blur license plates
        filter: Type of filter to apply ("Gauß Filter", "Schwärzen", "Mosaik")
        progress_callback: Optional callback function for progress bar updates
        """
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError(f"Kann Video nicht öffnen: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            boxes = []

            if blur_faces and self.face_detector is not None:
                boxes += self.face_detector.detect(frame)

            if blur_plates and self.plate_detector is not None:
                boxes += self.plate_detector.detect(frame)

            # Apply selected filter
            if filter == "Gauß Filter":
                processed = gaussian_blur_regions(frame, boxes)
            elif filter == "Schwärzen":
                processed = blacken_regions(frame, boxes)
            elif filter == "Mosaik":
                processed = mosaic_regions(frame, boxes)

            out.write(processed)

            frame_idx += 1
            if progress_callback:
                progress_callback(frame_idx, frame_count)

        cap.release()
        out.release()
