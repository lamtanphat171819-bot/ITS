"""Counting vehicle crossings by class, line, and direction."""

from dataclasses import dataclass
from typing import Iterable, NamedTuple


VEHICLE_CLASSES = ("motorcycle", "car", "bus", "truck")
DIRECTIONS = ("A_to_B", "B_to_A")


@dataclass(frozen=True)
class CountingLine:
    """Vạch đếm với hai đầu mút xác định."""

    name: str
    start: tuple[float, float]
    end: tuple[float, float]


class TrackPosition(NamedTuple):
    """Vị trí đáy giữa của một phương tiện đang được theo dõi."""

    track_id: int
    class_name: str
    x: float
    y: float


def _signed_side(x: float, y: float, line: CountingLine) -> float:
    """Tính vị trí có dấu; phía A dương và phía B âm."""
    ax, ay = line.start
    bx, by = line.end
    return (bx - ax) * (y - ay) - (by - ay) * (x - ax)


def _crosses_segment(
    previous: tuple[float, float],
    current: tuple[float, float],
    line: CountingLine,
) -> bool:
    """Kiểm tra điểm giao có nằm trên đoạn vạch hữu hạn hay không."""
    previous_side = _signed_side(*previous, line)
    current_side = _signed_side(*current, line)
    ratio = previous_side / (previous_side - current_side)
    crossing_x = previous[0] + ratio * (current[0] - previous[0])
    crossing_y = previous[1] + ratio * (current[1] - previous[1])
    ax, ay = line.start
    dx, dy = line.end[0] - ax, line.end[1] - ay
    length_squared = dx * dx + dy * dy
    projection = ((crossing_x - ax) * dx + (crossing_y - ay) * dy) / length_squared
    return -1e-6 <= projection <= 1 + 1e-6


class VehicleCounter:
    """Đếm tối đa một lần cho mỗi ID theo dõi trên từng vạch."""

    def __init__(self, lines: Iterable[CountingLine]) -> None:
        """Khởi tạo trạng thái vị trí và bộ đếm."""
        self.lines = list(lines)
        if any(line.start == line.end for line in self.lines):
            raise ValueError("Hai điểm của một vạch đếm không được trùng nhau.")
        if len({line.name for line in self.lines}) != len(self.lines):
            raise ValueError("Tên các vạch đếm phải là duy nhất.")
        self._last_positions: dict[tuple[str, int], tuple[float, float, int]] = {}
        self._counted: set[tuple[str, int]] = set()
        self._counts = {
            (line.name, direction, class_name): 0
            for line in self.lines
            for direction in DIRECTIONS
            for class_name in VEHICLE_CLASSES
        }

    def update(self, tracks: Iterable[TrackPosition]) -> None:
        """Cập nhật bộ đếm từ các vị trí xe của khung hình hiện tại."""
        for track in tracks:
            class_name = track.class_name.lower()
            if class_name not in VEHICLE_CLASSES:
                continue
            for line in self.lines:
                key = (line.name, track.track_id)
                signed_side = _signed_side(track.x, track.y, line)
                side = 0 if abs(signed_side) < 1e-6 else (1 if signed_side > 0 else -1)
                if side == 0:
                    continue
                previous = self._last_positions.get(key)
                if previous is not None and previous[2] != side and key not in self._counted:
                    old_position = (previous[0], previous[1])
                    if _crosses_segment(old_position, (track.x, track.y), line):
                        direction = "A_to_B" if previous[2] > side else "B_to_A"
                        self._counts[(line.name, direction, class_name)] += 1
                        self._counted.add(key)
                self._last_positions[key] = (track.x, track.y, side)

    def count_for(self, line: str, direction: str, class_name: str) -> int:
        """Trả về số xe theo vạch, hướng và lớp."""
        return self._counts[(line, direction, class_name)]

    def records(self) -> list[tuple[str, str, str, int]]:
        """Trả về toàn bộ tổ hợp bộ đếm, kể cả số lượng bằng không."""
        return [
            (line, direction, class_name, count)
            for (line, direction, class_name), count in self._counts.items()
        ]
