from ppe.compliance import Detection, PersonStatus, TrackSmoother, assign_ppe, overall_status

P = [100, 100, 200, 400]  # person box, 300 px tall


def helmet(cls="helmet", conf=0.9, box=(130, 100, 170, 140)):
    return Detection(cls, list(box), conf)


def vest(cls="vest", conf=0.9, box=(110, 180, 190, 300)):
    return Detection(cls, list(box), conf)


def test_compliant_worker():
    [s] = assign_ppe([Detection("Person", P), helmet(), vest()])
    assert s.items == {"helmet": "ok", "vest": "ok"}
    assert s.overall == "compliant"


def test_violation_and_unknown():
    [s] = assign_ppe([Detection("Person", P), helmet("no_helmet")])
    assert s.items == {"helmet": "violation", "vest": "unknown"}
    assert s.overall == "violation"


def test_nothing_detected_is_unknown_not_violation():
    [s] = assign_ppe([Detection("Person", P)])
    assert s.overall == "unknown"


def test_higher_confidence_wins_on_conflict():
    [s] = assign_ppe([Detection("Person", P), helmet("helmet", 0.4), helmet("no_helmet", 0.8)])
    assert s.items["helmet"] == "violation"
    [s] = assign_ppe([Detection("Person", P), helmet("helmet", 0.9), helmet("no_helmet", 0.3)])
    assert s.items["helmet"] == "ok"


def test_helmet_at_feet_is_not_attached():
    # a "helmet" box near the bottom of the person (e.g. carried in hand / on the ground)
    [s] = assign_ppe([Detection("Person", P), helmet(box=(130, 360, 170, 395))])
    assert s.items["helmet"] == "unknown"


def test_item_outside_any_person_is_ignored():
    [s] = assign_ppe([Detection("Person", P), helmet(box=(500, 100, 540, 140))])
    assert s.items["helmet"] == "unknown"


def test_item_goes_to_the_person_that_contains_it_most():
    a, b = [0, 0, 100, 300], [80, 0, 180, 300]
    h = Detection("helmet", [110, 10, 150, 50])  # fully inside b, outside a
    sa, sb = assign_ppe([Detection("Person", a), Detection("Person", b), h])
    assert sa.items["helmet"] == "unknown" and sb.items["helmet"] == "ok"


def test_min_containment_threshold():
    half_out = helmet(box=(180, 100, 240, 130))  # one third inside the person
    [s] = assign_ppe([Detection("Person", P), half_out])
    assert s.items["helmet"] == "unknown"
    [s] = assign_ppe([Detection("Person", P), half_out], min_containment=0.3)
    assert s.items["helmet"] == "ok"


def test_overall_status_rules():
    assert overall_status(["ok", "ok"]) == "compliant"
    assert overall_status(["ok", "violation"]) == "violation"
    assert overall_status(["ok", "unknown"]) == "unknown"
    assert overall_status([]) == "unknown"


def test_smoother_majority_and_warmup():
    sm = TrackSmoother(window=5, min_votes=3)
    st = lambda h: PersonStatus(P, 1, {"helmet": h, "vest": "ok"})  # noqa: E731
    assert sm.update(st("ok"))["helmet"] == "unknown"       # not enough votes yet
    sm.update(st("ok"))
    assert sm.update(st("violation"))["helmet"] == "ok"     # 2 ok vs 1 violation
    assert sm.update(st("unknown"))["helmet"] == "ok"       # unknown frames do not vote
    sm.update(st("violation")); sm.update(st("violation"))
    assert sm.update(st("violation"))["helmet"] == "violation"  # window slid past the old oks


def test_smoother_keeps_tracks_separate_and_passes_untracked():
    sm = TrackSmoother(window=3, min_votes=1)
    assert sm.update(PersonStatus(P, 1, {"helmet": "ok"}))["helmet"] == "ok"
    assert sm.update(PersonStatus(P, 2, {"helmet": "violation"}))["helmet"] == "violation"
    assert sm.update(PersonStatus(P, None, {"helmet": "unknown"}))["helmet"] == "unknown"
