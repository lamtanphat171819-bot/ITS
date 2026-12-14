"""Shared image helpers for frame processing."""

import cv2
import numpy as np

from .counter import CountingLine


def resize_frame(frame: np.ndarray, width: int | None) -> np.ndarray:
    """Đổi kích thước khung hình và giữ nguyên tỷ lệ."""
    if width is None or frame.shape[1] == width:
        return frame
    height = max(1, round(frame.shape[0] * width / frame.shape[1]))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def fit_display_frame(
    frame: np.ndarray, max_width: int, max_height: int
) -> tuple[np.ndarray, float]:
    """Thu nhỏ ảnh vừa khung giới hạn và trả về hệ số thu nhỏ."""
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale == 1.0:
        return frame, scale
    display_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, display_size, interpolation=cv2.INTER_AREA), scale


def prepare_display_window(window_name: str, frame: np.ndarray) -> None:
    """Tạo cửa sổ co giãn và đặt ở góc trên bên trái."""
    height, width = frame.shape[:2]
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, width, height)
    cv2.moveWindow(window_name, 0, 0)


def scale_counting_lines(
    lines: list[CountingLine],
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> list[CountingLine]:
    """Đổi tọa độ vạch từ ảnh gốc sang kích thước khung xử lý."""
    source_width, source_height = source_size
    target_width, target_height = target_size
    scale_x = target_width / source_width
    scale_y = target_height / source_height
    return [
        CountingLine(
            line.name,
            (line.start[0] * scale_x, line.start[1] * scale_y),
            (line.end[0] * scale_x, line.end[1] * scale_y),
        )
        for line in lines
    ]
