import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_association import evaluate  # noqa: E402


def test_association_on_synthetic_ground_truth(tmp_path):
    root = tmp_path / "ds"
    (root / "images" / "test").mkdir(parents=True)
    (root / "labels" / "test").mkdir(parents=True)
    Image.new("RGB", (100, 100)).save(root / "images" / "test" / "a.jpg")
    # person 0.2-0.6 x, 0.1-0.9 y; helmet on the head; vest on the torso; stray helmet far away
    (root / "labels" / "test" / "a.txt").write_text(
        "2 0.4 0.5 0.4 0.8\n"
        "0 0.4 0.15 0.1 0.08\n"
        "1 0.4 0.45 0.3 0.3\n"
        "0 0.9 0.9 0.05 0.05\n")
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/test\nval: images/test\ntest: images/test\n"
        "names:\n  0: helmet\n  1: vest\n  2: Person\n")
    rep = evaluate(str(root / "data.yaml"), "test")
    assert rep["persons"] == 1
    assert rep["item_boxes_total"] == {"helmet": 2, "vest": 1}
    assert rep["item_boxes_attached_pct"] == {"helmet": 50.0, "vest": 100.0}
    assert rep["person_status_pct"]["helmet"] == {"ok": 100.0}
    assert rep["person_status_pct"]["vest"] == {"ok": 100.0}
