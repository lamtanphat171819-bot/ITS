"""Loading, validating, and updating project configuration."""

import re
from pathlib import Path
from typing import Any

import yaml

from .counter import CountingLine

VEHICLE_CLASS_IDS = {2, 3, 5, 7}


def load_config(config_path: Path) -> dict[str, Any]:
    """Tải YAML và xác thực các thiết lập phát hiện."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình: {config_path}")
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError("Cấu hình YAML phải là một ánh xạ các khóa và giá trị.")

    config.setdefault("display_max_width", 1280)
    config.setdefault("display_max_height", 680)
    required = (
        "model_name", "confidence", "iou", "imgsz", "frame_stride",
        "resize_width", "classes", "lines",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Thiếu khóa cấu hình: {', '.join(missing)}")
    if not isinstance(config["model_name"], str) or not config["model_name"].strip():
        raise ValueError("model_name phải là chuỗi không rỗng.")
    for key in ("imgsz", "frame_stride"):
        value = config[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{key} phải là số nguyên dương.")
    for key in ("confidence", "iou"):
        value = config[key]
        if not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"{key} phải nằm trong khoảng từ 0 đến 1.")

    width = config["resize_width"]
    if width is not None and (
        not isinstance(width, int) or isinstance(width, bool) or width <= 0
    ):
        raise ValueError("resize_width phải là null hoặc số nguyên dương.")
    for key in ("display_max_width", "display_max_height"):
        value = config[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{key} phải là số nguyên dương.")
    classes = config["classes"]
    if not isinstance(classes, list) or any(
        not isinstance(value, int) or isinstance(value, bool) for value in classes
    ):
        raise ValueError("classes phải là danh sách ID lớp dạng số nguyên.")
    config["classes"] = list(dict.fromkeys(
        value for value in classes if value in VEHICLE_CLASS_IDS
    ))
    if not config["classes"]:
        raise ValueError("classes phải chứa ít nhất một lớp phương tiện COCO.")
    return config


def load_counting_lines(config: dict[str, Any], video_key: str) -> list[CountingLine]:
    """Lấy và xác thực các vạch thuộc tên video."""
    section = config["lines"]
    if isinstance(section, dict):
        entries = section.get(video_key, [])
    elif isinstance(section, list):
        entries = section
    else:
        raise ValueError("lines phải là danh sách hoặc ánh xạ theo tên video.")
    if not isinstance(entries, list):
        raise ValueError(f"Danh sách vạch của {video_key} không hợp lệ.")

    lines: list[CountingLine] = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ValueError(f"Định nghĩa vạch không hợp lệ cho {video_key}.")
        points = [entry.get("start"), entry.get("end")]
        if any(
            not isinstance(point, list)
            or len(point) != 2
            or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                   for value in point)
            for point in points
        ):
            raise ValueError(f"Tọa độ vạch {entry['name']} phải gồm hai điểm số.")
        start = (float(points[0][0]), float(points[0][1]))
        end = (float(points[1][0]), float(points[1][1]))
        if start == end:
            raise ValueError(f"Hai điểm của vạch {entry['name']} không được trùng nhau.")
        lines.append(CountingLine(entry["name"], start, end))
    if len({line.name for line in lines}) != len(lines):
        raise ValueError(f"Tên vạch trong {video_key} phải là duy nhất.")
    return lines


def save_counting_line(
    config_path: Path,
    video_key: str,
    name: str,
    start: tuple[int, int],
    end: tuple[int, int],
) -> None:
    """Lưu vạch mới theo tên video, giữ nguyên phần YAML không liên quan."""
    if not name.strip():
        raise ValueError("Tên vạch không được để trống.")
    if start == end:
        raise ValueError("Hai điểm của vạch không được trùng nhau.")
    config = load_config(config_path)
    section = config["lines"]
    if isinstance(section, list):
        by_video = {video_key: section} if section else {}
    elif isinstance(section, dict):
        by_video = dict(section)
    else:
        raise ValueError("lines phải là danh sách hoặc ánh xạ theo tên video.")

    entries = by_video.setdefault(video_key, [])
    if not isinstance(entries, list):
        raise ValueError(f"Danh sách vạch của {video_key} không hợp lệ.")
    if any(isinstance(item, dict) and item.get("name") == name for item in entries):
        raise ValueError(f"Vạch '{name}' đã tồn tại cho video {video_key}.")
    entries.append({
        "name": name,
        "start": [int(start[0]), int(start[1])],
        "end": [int(end[0]), int(end[1])],
    })

    text = config_path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    start_index = next(
        (index for index, row in enumerate(lines) if re.match(r"^lines\s*:", row)),
        None,
    )
    if start_index is None:
        raise ValueError("Không tìm thấy khóa lines cấp cao nhất trong YAML.")
    end_index = start_index + 1
    while end_index < len(lines) and (
        not lines[end_index].strip() or lines[end_index][0].isspace()
    ):
        end_index += 1
    replacement = yaml.safe_dump(
        {"lines": by_video}, sort_keys=False, allow_unicode=True
    )
    config_path.write_text(
        "".join(lines[:start_index]) + replacement + "".join(lines[end_index:]),
        encoding="utf-8",
    )
