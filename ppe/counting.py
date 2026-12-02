"""Line-crossing counter for tracked objects.

Each track is represented by an anchor point (bottom-centre of its box = where the feet
are, which is more stable than the box centre when people are partly occluded). A crossing
is counted when the segment between a track's previous and current anchor intersects the
counting line. Each track is counted at most once per direction, so jitter around the line
does not inflate the count. Points exactly on the line are ignored, so stepping onto
the line and back is not a crossing, while stepping onto it and then off the far side is.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import Point, segments_intersect, side_of_line


@dataclass
class LineCounter:
    a: Point
    b: Point
    count_in: int = 0
    count_out: int = 0
    _last: dict[int, Point] = field(default_factory=dict)
    _counted: dict[int, set] = field(default_factory=dict)
    events: list[tuple[int, int, str]] = field(default_factory=list)  # (frame, track_id, direction)

    def update(self, track_id: int, point: Point, frame: int = 0) -> str | None:
        side = side_of_line(self.a, self.b, point)
        if side == 0:  # standing on the line: not a crossing yet, keep the last clear side
            return None
        prev = self._last.get(track_id)
        self._last[track_id] = point
        if prev is None:
            return None
        s_prev = side_of_line(self.a, self.b, prev)
        if s_prev == side or not segments_intersect(prev, point, self.a, self.b):
            return None
        # "in" = moving from the left side of a->b to the right side
        direction = "in" if side < s_prev else "out"
        done = self._counted.setdefault(track_id, set())
        if direction in done:
            return None
        done.add(direction)
        if direction == "in":
            self.count_in += 1
        else:
            self.count_out += 1
        self.events.append((frame, track_id, direction))
        return direction

    @property
    def total(self) -> int:
        return self.count_in + self.count_out
