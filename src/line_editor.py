"""Interactive creation of per-video counting lines."""

from pathlib import Path

import cv2

from .configuration import load_config, load_counting_lines, save_counting_line
from .utils import fit_display_frame, prepare_display_window


def set_counting_line(video_path: Path, config_path: Path) -> None:
    """Hiển thị khung đầu tiên và lưu hai điểm được người dùng chọn."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")
    config = load_config(config_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Không thể mở video: {video_path}")
    success, frame = capture.read()
    capture.release()
    if not success:
        raise RuntimeError(f"Video không có khung hình đầu tiên: {video_path}")
    display_frame, scale = fit_display_frame(
        frame, config["display_max_width"], config["display_max_height"]
    )

    points: list[tuple[int, int]] = []
    display_points: list[tuple[int, int]] = []
    window_name = f"Set counting line - {video_path.name}"
    frame_height, frame_width = frame.shape[:2]
    print(f"Hệ số thu nhỏ cửa sổ: {scale:.4f}")

    def on_click(
        event: int, x: int, y: int, flags: int, param: object | None
    ) -> None:
        """Lưu tối đa hai lần nhấp chuột trái."""
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            display_points.append((x, y))
            original_x = min(frame_width - 1, max(0, round(x / scale)))
            original_y = min(frame_height - 1, max(0, round(y / scale)))
            points.append((original_x, original_y))

    prepare_display_window(window_name, display_frame)
    cv2.setMouseCallback(window_name, on_click)
    try:
        while len(points) < 2:
            preview = display_frame.copy()
            for point in display_points:
                cv2.circle(preview, point, 6, (0, 0, 255), -1)
            if len(display_points) == 2:
                cv2.line(
                    preview, display_points[0], display_points[1], (0, 255, 255), 2
                )
            cv2.imshow(window_name, preview)
            if cv2.waitKey(20) & 0xFF in (ord("q"), 27):
                print("Đã hủy thao tác tạo vạch.")
                return
        preview = display_frame.copy()
        for point in display_points:
            cv2.circle(preview, point, 6, (0, 0, 255), -1)
        cv2.line(
            preview, display_points[0], display_points[1], (0, 255, 255), 2
        )
        cv2.imshow(window_name, preview)
        cv2.waitKey(250)
    finally:
        cv2.destroyWindow(window_name)

    existing = load_counting_lines(config, video_path.name)
    existing_names = {line.name for line in existing}
    line_number = 1
    while f"line_{line_number}" in existing_names:
        line_number += 1
    default_name = f"line_{line_number}"
    entered_name = input(f"Tên vạch [{default_name}]: ").strip()
    name = entered_name or default_name
    save_counting_line(config_path, video_path.name, name, points[0], points[1])
    print(f"Đã lưu vạch '{name}' cho {video_path.name}: {points[0]} -> {points[1]}")
