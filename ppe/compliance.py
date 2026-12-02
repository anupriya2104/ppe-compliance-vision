"""Per-person PPE compliance from raw detections.

A detector outputs independent boxes (Person, helmet, no_helmet, vest, no_vest, ...).
Compliance is a *per-person* question, so each PPE box is assigned to the person box
that contains most of it, and each person gets a status per required item:

    "ok"         a positive item (e.g. helmet) is assigned to them
    "violation"  a negative item (e.g. no_helmet) is assigned to them
    "unknown"    neither was detected (occluded, too small, cropped, ...)

If both a positive and a negative box are assigned, the more confident one wins.
Over video, `TrackSmoother` takes a majority vote over the last N frames per track so a
single missed detection does not flip a worker to "violation".
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable

from .geometry import Box, center, containment

# Ultralytics construction-ppe class names
PERSON = "Person"
DEFAULT_ITEMS: dict[str, tuple[str, str]] = {
    # item: (positive class, negative class)
    "helmet": ("helmet", "no_helmet"),
    "vest": ("vest", "no_vest"),
}
# Where on the body an item must be (fraction of person height measured from the top).
# A helmet whose centre sits at the person's feet is a false association, not a helmet.
DEFAULT_REGIONS: dict[str, tuple[float, float]] = {
    "helmet": (0.0, 0.45),
    "vest": (0.1, 0.85),
}


@dataclass
class Detection:
    cls: str
    box: Box
    conf: float = 1.0
    track_id: int | None = None


@dataclass
class PersonStatus:
    box: Box
    track_id: int | None
    items: dict[str, str] = field(default_factory=dict)

    @property
    def overall(self) -> str:
        return overall_status(self.items.values())


def overall_status(item_statuses: Iterable[str]) -> str:
    s = list(item_statuses)
    if "violation" in s:
        return "violation"
    if s and all(x == "ok" for x in s):
        return "compliant"
    return "unknown"


def _in_region(item_box: Box, person_box: Box, region: tuple[float, float]) -> bool:
    _, cy = center(item_box)
    h = person_box[3] - person_box[1]
    if h <= 0:
        return False
    rel = (cy - person_box[1]) / h
    return region[0] <= rel <= region[1]


def assign_ppe(
    detections: list[Detection],
    items: dict[str, tuple[str, str]] = DEFAULT_ITEMS,
    regions: dict[str, tuple[float, float]] = DEFAULT_REGIONS,
    min_containment: float = 0.5,
) -> list[PersonStatus]:
    persons = [d for d in detections if d.cls == PERSON]
    cls_to_item: dict[str, tuple[str, bool]] = {}
    for item, (pos, neg) in items.items():
        cls_to_item[pos] = (item, True)
        cls_to_item[neg] = (item, False)

    # best[(person_idx, item)] = (conf, is_positive)
    best: dict[tuple[int, str], tuple[float, bool]] = {}
    for d in detections:
        if d.cls not in cls_to_item:
            continue
        item, positive = cls_to_item[d.cls]
        region = regions.get(item, (0.0, 1.0))
        scores = [
            (containment(d.box, p.box), i)
            for i, p in enumerate(persons)
            if _in_region(d.box, p.box, region)
        ]
        if not scores:
            continue
        frac, idx = max(scores)
        if frac < min_containment:
            continue
        key = (idx, item)
        if key not in best or d.conf > best[key][0]:
            best[key] = (d.conf, positive)

    out = []
    for i, p in enumerate(persons):
        st = {}
        for item in items:
            if (i, item) in best:
                st[item] = "ok" if best[(i, item)][1] else "violation"
            else:
                st[item] = "unknown"
        out.append(PersonStatus(box=p.box, track_id=p.track_id, items=st))
    return out


class TrackSmoother:
    """Majority vote over the last `window` known (non-"unknown") statuses per track and item."""

    def __init__(self, window: int = 15, min_votes: int = 3):
        self.window = window
        self.min_votes = min_votes
        self._hist: dict[tuple[int, str], deque] = defaultdict(lambda: deque(maxlen=self.window))

    def update(self, status: PersonStatus) -> dict[str, str]:
        if status.track_id is None:
            return dict(status.items)
        smoothed = {}
        for item, s in status.items.items():
            h = self._hist[(status.track_id, item)]
            if s != "unknown":
                h.append(s)
            if len(h) < self.min_votes:
                smoothed[item] = "unknown"
            else:
                (top, _), = Counter(h).most_common(1)
                smoothed[item] = top
        return smoothed
