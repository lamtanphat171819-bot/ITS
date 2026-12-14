"""Drawing detections, counting lines, and live counters."""

from collections.abc import Sequence

import cv2
import numpy as np

from .counter import DIRECTIONS, VEHICLE_CLASSES, CountingLine, VehicleCounter
from .detector_tracker import VehicleDetection


def annotate_frame(
    frame: np.ndarray,
    detections: Sequence[VehicleDetection],
    lines: Sequence[CountingLine],
    counter: VehicleCounter,
) -> np.ndarray:
    """Vẽ hộp xe, vạch đếm và bộ đếm lên khung hình."""
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        label = f"{detection.class_name} ID:{detection.track_id}"
        cv2.putText(frame, label, (x1, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)

    for line in lines:
        start = (round(line.start[0]), round(line.start[1]))
        end = (round(line.end[0]), round(line.end[1]))
        cv2.line(frame, start, end, (0, 255, 255), 2)
        midpoint = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
        cv2.putText(frame, line.name, midpoint, cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 255), 2)

    row = 24
    for line in lines:
        for direction in DIRECTIONS:
            values = " ".join(
                f"{class_name}={counter.count_for(line.name, direction, class_name)}"
                for class_name in VEHICLE_CLASSES
            )
            text = f"{line.name} {direction}: {values}"
            cv2.putText(frame, text, (10, row), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2)
            row += 24
    return frame
