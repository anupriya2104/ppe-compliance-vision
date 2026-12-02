"""Small, dependency-free geometry helpers (boxes are [x1, y1, x2, y2] in pixels)."""
from __future__ import annotations

from typing import Sequence

Box = Sequence[float]
Point = Sequence[float]


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def iou(a: Box, b: Box) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def containment(inner: Box, outer: Box) -> float:
    """Fraction of `inner`'s area that lies inside `outer` (0..1)."""
    a = area(inner)
    return intersection(inner, outer) / a if a > 0 else 0.0


def center(b: Box) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def bottom_center(b: Box) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, float(b[3]))


def _orient(p: Point, q: Point, r: Point) -> float:
    """Signed area of triangle pqr: >0 if r is left of p->q, <0 if right, 0 if collinear."""
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def side_of_line(a: Point, b: Point, p: Point) -> int:
    v = _orient(a, b, p)
    return 1 if v > 0 else (-1 if v < 0 else 0)


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True if segment p1-p2 properly crosses segment q1-q2 (touching endpoints counts)."""
    d1 = _orient(q1, q2, p1)
    d2 = _orient(q1, q2, p2)
    d3 = _orient(p1, p2, q1)
    d4 = _orient(p1, p2, q2)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True

    def on_seg(p, q, r):  # r collinear with p-q and within its bounding box
        return min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])

    if d1 == 0 and on_seg(q1, q2, p1):
        return True
    if d2 == 0 and on_seg(q1, q2, p2):
        return True
    if d3 == 0 and on_seg(p1, p2, q1):
        return True
    if d4 == 0 and on_seg(p1, p2, q2):
        return True
    return False
