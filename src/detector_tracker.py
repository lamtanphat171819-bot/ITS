"""YOLO vehicle detection and ByteTrack tracking."""

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from ultralytics import YOLO


@dataclass(frozen=True)
class VehicleDetection:
    """Thông tin phát hiện phương tiện đã có ID theo dõi."""

    track_id: int
    class_name: str
    box: tuple[int, int, int, int]

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Trả về điểm giữa cạnh đáy của hộp."""
        x1, _, x2, y2 = self.box
        return (x1 + x2) / 2, float(y2)


class DetectorTracker:
    """Phát hiện phương tiện và duy trì ID bằng ByteTrack."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        """Tạo mô hình YOLO với cấu hình hiện tại."""
        self.config = config
        self.model = YOLO(config["model_name"])

    def detect(self, frame: np.ndarray) -> list[VehicleDetection]:
        """Trả về các hộp xe và ID theo dõi trong một khung hình."""
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=self.config["classes"],
            imgsz=self.config["imgsz"],
            conf=self.config["confidence"],
            iou=self.config["iou"],
            device="cpu",
            verbose=False,
        )
        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        if boxes.id is None:
            return []

        track_ids = boxes.id.int().cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()
        coordinates = boxes.xyxy.int().cpu().tolist()
        return [
            VehicleDetection(
                int(track_id),
                str(self.model.names[int(class_id)]),
                (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
            )
            for track_id, class_id, box in zip(track_ids, class_ids, coordinates)
        ]
