import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from park.classify import Logistic, OccupancyModel
from park.features import FEATURES, BayMeasurer
from park.geometry import Bay, Layout, bay_size_m, calibrate, grid_row, load_layout, patch_sizes
from park.occupancy import OccupancyCounter, Smoothing

ROOT = Path(__file__).resolve().parents[1]


def tilted_row():
    """A row of 4 bays (10 x 5 m) seen by a tilted camera: a trapezoid."""
    return [(100, 300), (500, 290), (460, 120), (160, 125)]


def test_grid_row_bays_equal_on_ground():
    corners = tilted_row()
    H = calibrate(corners, [[0, 0], [10, 0], [10, 5], [0, 5]])
    bays = grid_row(*corners, 4)
    widths = [bay_size_m(b, H)[0] for b in bays]
    assert np.allclose(widths, 2.5, atol=1e-3)
    assert [b.id for b in bays] == ["A1", "A2", "A3", "A4"]


def test_patch_size_follows_real_size():
    corners = tilted_row()
    H = calibrate(corners, [[0, 0], [10, 0], [10, 5], [0, 5]])
    lay = Layout((640, 400), grid_row(*corners, 4), H)
    assert all(s == (30, 60) for s in patch_sizes(lay))


def test_layout_round_trip(tmp_path):
    corners = tilted_row()
    cal = {"image": [list(c) for c in corners], "ground_m": [[0, 0], [10, 0], [10, 5], [0, 5]]}
    lay = Layout((640, 400), grid_row(*corners, 4), calibrate(cal["image"], cal["ground_m"]), cal)
    lay.save(tmp_path / "b.json")
    back = load_layout(tmp_path / "b.json")
    assert len(back.bays) == 4 and np.allclose(back.bays[2].poly, lay.bays[2].poly, atol=0.01)
    assert np.allclose(back.H, lay.H, atol=1e-6)


def test_logistic_learns_separable_data():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (200, 2)), rng.normal(4, 1, (200, 2))]
    y = np.r_[np.zeros(200), np.ones(200)]
    m = Logistic(["a", "b"]).fit(X, y)
    assert ((m.prob(X) > 0.5) == y).mean() > 0.97
    m2 = Logistic.from_json(json.loads(json.dumps(m.to_json())))
    assert np.allclose(m2.prob(X), m.prob(X))


def scene(car_in_bay):
    """Grey asphalt with one bay, optionally a car in it."""
    img = np.full((400, 640, 3), 100, np.uint8)
    img = np.clip(img + np.random.default_rng(1).normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    poly = np.float32([[200, 300], [300, 300], [300, 100], [200, 100]])
    cv2.polylines(img, [poly.astype(np.int32)], True, (230, 230, 230), 3)
    if car_in_bay:
        cv2.rectangle(img, (215, 120), (285, 280), (40, 40, 170), -1)
        cv2.rectangle(img, (220, 140), (280, 165), (20, 20, 30), -1)
        cv2.rectangle(img, (220, 245), (280, 262), (20, 20, 30), -1)
    lay = Layout((640, 400), [Bay("A1", poly)])
    return img, lay


def test_car_has_more_edges_than_empty_bay():
    empty, lay = scene(False)
    car, _ = scene(True)
    m = BayMeasurer(lay)
    fe, _, _ = m.measure(empty)
    fc, _, _ = m.measure(car)
    e = FEATURES.index("edge")
    assert fc[0, e] > fe[0, e] + 0.02
    assert fc[0, FEATURES.index("chroma")] > fe[0, FEATURES.index("chroma")]


def test_painted_lines_are_not_measured():
    empty, lay = scene(False)
    f, _, _ = BayMeasurer(lay).measure(empty)
    assert f[0, FEATURES.index("edge")] < 0.01


class FixedProb:
    """Stands in for the classifier: returns a scripted probability."""
    no_bg = True

    def __init__(self, seq):
        self.seq, self.i = list(seq), 0

    def prob(self, X, has_bg):
        p = self.seq[min(self.i, len(self.seq) - 1)]
        self.i += 1
        return np.full(len(X), p)


def run_probs(seq, step_s, sm=None):
    img, lay = scene(False)
    c = OccupancyCounter(lay, FixedProb(seq), step_s, smoothing=sm or Smoothing(), use_background=False)
    return [bool(c.update(img)[0][0]) for _ in seq]


def test_single_frame_blip_is_ignored_in_video():
    seq = [0.1] * 10 + [0.95] + [0.1] * 10            # a person crossing for one frame
    assert not any(run_probs(seq, 1.0))


def test_real_arrival_is_reported_after_dwell():
    seq = [0.1] * 5 + [0.95] * 30
    out = run_probs(seq, 1.0)
    first = out.index(True)
    assert 5 + 8 <= first <= 5 + 16                    # dwell 8 s plus a little EMA lag


def test_timelapse_reacts_on_next_frame():
    seq = [0.1] * 3 + [0.95] * 3                        # photos 2 minutes apart
    assert run_probs(seq, 120.0) == [False] * 3 + [True] * 3


def test_hysteresis_keeps_state_near_half():
    seq = [0.9] * 5 + [0.55, 0.45, 0.55, 0.45] * 5
    assert all(run_probs(seq, 120.0))


def test_end_to_end_on_short_clip(tmp_path):
    """Render a short busy clip, train on it, run run.py, check the log and chart."""
    sys.path.insert(0, str(ROOT))
    from make_clips import make_clip
    lab = make_clip("lot_d", tmp_path, step_s=60, start_h=10, end_h=10.5, tag="t")
    from train import train
    model, _ = train([str(tmp_path / "t")])
    model.save(tmp_path / "m.json")
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), str(tmp_path / "t.mp4"), "--bays", str(tmp_path / "t.json"),
                        "--model", str(tmp_path / "m.json"), "--frame-s", "60", "--every-s", "60",
                        "--start", "10:00", "-o", str(tmp_path / "out")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    rows = (tmp_path / "out" / "occupancy.csv").read_text().strip().splitlines()
    assert len(rows) == 31 and rows[0].startswith("time,occupied,free,rate,A1")
    assert (tmp_path / "out" / "occupancy_chart.png").stat().st_size > 10000
    occ = np.array(lab["occupied"])
    counted = np.array([int(r.split(",")[1]) for r in rows[1:]])
    assert np.abs(counted - occ.sum(1)).mean() < 1.5


def test_define_bays_scripted(tmp_path):
    img = np.full((400, 640, 3), 100, np.uint8)
    cv2.imwrite(str(tmp_path / "f.jpg"), img)
    rows = [{"prefix": "A", "n": 4, "corners": [list(c) for c in tilted_row()]},
            {"prefix": "B", "n": 3, "corners": [[100, 380], [480, 380], [480, 320], [100, 320]]}]
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    r = subprocess.run([sys.executable, str(ROOT / "define_bays.py"), str(tmp_path / "f.jpg"), "-o",
                        str(tmp_path / "bays.json"), "--rows", str(tmp_path / "rows.json")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    lay = load_layout(tmp_path / "bays.json")
    assert [b.id for b in lay.bays] == ["A1", "A2", "A3", "A4", "B1", "B2", "B3"]
    assert np.allclose(bay_size_m(lay.bays[0], lay.H), (2.5, 5.0), atol=1e-3)
