"""Điểm vào dòng lệnh của bộ đếm phương tiện."""

import argparse
from pathlib import Path

from src.line_editor import set_counting_line
from src.pipeline import run_counting


def main() -> None:
    """Đọc tham số và chọn chế độ tạo vạch hoặc đếm xe."""
    parser = argparse.ArgumentParser(
        description="Phát hiện và theo dõi phương tiện trong video bằng CPU."
    )
    parser.add_argument("--video", required=True, type=Path, help="Tệp video đầu vào.")
    parser.add_argument(
        "--config",
        default=Path("config.yaml"),
        type=Path,
        help="Tệp cấu hình YAML (mặc định: config.yaml).",
    )
    parser.add_argument(
        "--set-line",
        action="store_true",
        help="Chọn hai điểm vạch đếm trên khung hình đầu tiên.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Hiển thị video khi đang xử lý; nhấn q để dừng.",
    )
    args = parser.parse_args()

    try:
        if args.set_line:
            set_counting_line(args.video, args.config)
        else:
            run_counting(args.video, args.config, args.show)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Lỗi: {error}\n")


if __name__ == "__main__":
    main()
