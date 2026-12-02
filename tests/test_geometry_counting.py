import pytest

from ppe.counting import LineCounter
from ppe.geometry import (area, bottom_center, containment, intersection, iou, segments_intersect,
                          side_of_line)


def test_area_and_degenerate_boxes():
    assert area([0, 0, 10, 5]) == 50
    assert area([5, 5, 5, 10]) == 0
    assert area([10, 10, 0, 0]) == 0


def test_iou_cases():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_containment_is_asymmetric():
    small, big = [2, 2, 4, 4], [0, 0, 10, 10]
    assert containment(small, big) == 1.0
    assert containment(big, small) == pytest.approx(4 / 100)
    assert intersection(small, big) == 4


def test_bottom_center():
    assert bottom_center([0, 0, 10, 20]) == (5.0, 20.0)


def test_side_of_line():
    a, b = (0, 0), (10, 0)
    assert side_of_line(a, b, (5, 5)) == 1
    assert side_of_line(a, b, (5, -5)) == -1
    assert side_of_line(a, b, (5, 0)) == 0


@pytest.mark.parametrize("p1,p2,expected", [
    ((5, -5), (5, 5), True),     # crosses the middle
    ((15, -5), (15, 5), False),  # crosses the infinite line but beyond the segment
    ((5, 1), (5, 5), False),     # stays on one side
    ((5, -5), (5, 0), True),     # ends exactly on the line
    ((0, 0), (10, 0), True),     # collinear overlap
])
def test_segments_intersect(p1, p2, expected):
    assert segments_intersect(p1, p2, (0, 0), (10, 0)) is expected


def test_counter_counts_in_and_out():
    c = LineCounter((0, 50), (100, 50))
    assert c.update(1, (50, 40), 0) is None      # first sighting: nothing to compare
    d1 = c.update(1, (50, 60), 1)
    c.update(2, (20, 70), 0)
    d2 = c.update(2, (20, 30), 1)
    assert {d1, d2} == {"in", "out"}
    assert c.count_in == 1 and c.count_out == 1 and c.total == 2
    assert [e[1] for e in c.events] == [1, 2]


def test_counter_ignores_jitter_on_the_line():
    c = LineCounter((0, 50), (100, 50))
    for f, y in enumerate([40, 60, 40, 60, 40, 60]):
        c.update(7, (50, y), f)
    # one crossing per direction at most, however often the track wobbles across
    assert c.count_in + c.count_out == 2


def test_counter_ignores_crossing_outside_segment():
    c = LineCounter((0, 50), (100, 50))
    c.update(1, (150, 40)); c.update(1, (150, 60))
    assert c.total == 0


def test_counter_touch_without_crossing():
    c = LineCounter((0, 50), (100, 50))
    c.update(1, (50, 40)); c.update(1, (50, 50)); c.update(1, (50, 40))
    assert c.total == 0


def test_counter_tracks_are_independent():
    c = LineCounter((0, 50), (100, 50))
    for tid in range(5):
        c.update(tid, (10 * tid + 5, 40)); c.update(tid, (10 * tid + 5, 60))
    assert c.total == 5


def test_counter_crossing_via_a_point_on_the_line():
    c = LineCounter((0, 50), (100, 50))
    c.update(1, (50, 40)); c.update(1, (50, 50)); c.update(1, (50, 60))
    assert c.total == 1
