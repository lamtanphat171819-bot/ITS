"""Video processing, annotation, and counting output."""

import csv
import time
from pathlib import Path

import cv2

from .annotation import annotate_frame
from .configuration import load_config, load_counting_lines
from .counter import CountingLine, TrackPosition, VehicleCounter
from .detector_tracker import DetectorTracker
from .utils import (
    fit_display_frame,
    prepare_display_window,
    resize_frame,
    scale_counting_lines,
)


def write_counts(path: Path, records: list[tuple[str, str, str, int]]) -> None:
    """Ghi bộ đếm vào CSV với tiêu đề yêu cầu."""
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("line", "direction", "class", "count"))
        writer.writerows(records)


def run_counting(video_path: Path, config_path: Path, show: bool = False) -> None:
    """Theo dõi video, đếm giao cắt và lưu video cùng CSV."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")
    config = load_config(config_path)
    lines = load_counting_lines(config, video_path.name)
    if not lines:
        print(
            f"Chưa có vạch đếm cho {video_path.name}. "
            "Hãy chạy lại với --set-line trước."
        )
        return

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Không thể mở video: {video_path}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    frame_stride = config["frame_stride"]
    if source_fps <= 0:
        capture.release()
        raise RuntimeError("Không đọc được FPS của video đầu vào.")

    output_dir = Path("data") / "output" / video_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    output_video = output_dir / "annotated.mp4"
    output_csv = output_dir / "counts.csv"
    detector = DetectorTracker(config)
    counter: VehicleCounter | None = None
    processing_lines: list[CountingLine] | None = None
    writer: cv2.VideoWriter | None = None
    frame_number = 0
    processed_frames = 0
    started_at = time.perf_counter()
    display_window = "Traffic counter"
    display_window_ready = False
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_number += 1
            if (frame_number - 1) % frame_stride != 0:
                continue

            source_height, source_width = frame.shape[:2]
            frame = resize_frame(frame, config["resize_width"])
            if processing_lines is None:
                processing_lines = scale_counting_lines(
                    lines,
                    (source_width, source_height),
                    (frame.shape[1], frame.shape[0]),
                )
                counter = VehicleCounter(processing_lines)
            if counter is None:
                raise RuntimeError("Không thể khởi tạo bộ đếm.")
            detections = detector.detect(frame)
            positions = [
                TrackPosition(d.track_id, d.class_name, *d.bottom_center)
                for d in detections
            ]
            counter.update(positions)
            print(f"Frame {frame_number}: {[(d.track_id, d.class_name) for d in detections]}")
            annotated = annotate_frame(frame, detections, processing_lines, counter)

            if writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_video),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    source_fps / frame_stride,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Không thể tạo video đầu ra: {output_video}")
            writer.write(annotated)
            processed_frames += 1
            if show:
                display_frame, display_scale = fit_display_frame(
                    annotated,
                    config["display_max_width"],
                    config["display_max_height"],
                )
                if not display_window_ready:
                    prepare_display_window(display_window, display_frame)
                    print(f"Hệ số thu nhỏ cửa sổ: {display_scale:.4f}")
                    display_window_ready = True
                cv2.imshow(display_window, display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    if processed_frames == 0 or counter is None:
        raise RuntimeError(f"Video không có khung hình có thể xử lý: {video_path}")
    records = counter.records()
    write_counts(output_csv, records)

    print("line | direction | class | count")
    for line, direction, class_name, count in records:
        print(f"{line} | {direction} | {class_name} | {count}")
    elapsed = time.perf_counter() - started_at
    print(f"Total frames processed: {processed_frames}")
    print(f"Processing FPS: {processed_frames / elapsed:.2f}")
    print(f"Saved video: {output_video}")
    print(f"Saved counts: {output_csv}")
