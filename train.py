"""Train the per-bay classifier on labelled clips (synthetic or your own).

A labelled clip is a video plus a JSON with the bays and, per frame, which bays
are occupied (the format make_clips.py writes; for your own camera, write the
same format by hand for a few dozen frames).

The background measurements depend on what the counter has already decided,
so training runs the counter itself over each clip (first pass without
background features, second pass with them) and collects features and labels.

    python train.py synthetic/lot_a synthetic/lot_b -o models/default.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from park.classify import OccupancyModel
from park.features import FEATURES
from park.geometry import Bay, Layout, calibrate
from park.occupancy import OccupancyCounter


def load_labelled(stem):
    stem = Path(stem)
    j = json.loads(stem.with_suffix(".json").read_text())
    cal = j["calibration"]
    layout = Layout(tuple(j["image_size"]), [Bay(b["id"], np.float32(b["poly"])) for b in j["bays"]],
                    calibrate(cal["image"], cal["ground_m"]), cal)
    step_s = j.get("step_s", j.get("step_min", 1) * 60.0)
    return layout, np.array(j["occupied"], bool), float(step_s), stem.with_suffix(".mp4")


def frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f


def collect(stem, model=None, oracle_bg=True, use=None):
    """Run a counter over a labelled clip; return features, labels, has-background flags.

    With oracle_bg the bay's empty picture is learned from the TRUE labels (only for
    training, so the background features look the way they will once the counter has
    settled); otherwise from the counter's own decisions."""
    layout, occ, step_s, video = load_labelled(stem)
    Xs, ys, hb = [], [], []
    counter = OccupancyCounter(layout, model or _bootstrap_model(), step_s)
    for t, f in enumerate(frames(video)):
        X, motion, patches = counter.meas.measure(f)
        if t == 0 and use is not None and not any(u in ("edge", "grad", "texture", "chroma") for u in use):
            counter.meas.set_background(patches)     # background-only: start from the first frame
            X, motion, patches = counter.meas.measure(f)
        has = counter.meas.has_background()
        Xs.append(X)
        ys.append(occ[t])
        hb.append(has)
        empty = ~occ[t] if oracle_bg else ~counter.state
        counter.meas.update_background(patches, empty, motion)
    return np.concatenate(Xs), np.concatenate(ys).astype(float), np.concatenate(hb)


def _bootstrap_model():
    from park.classify import Logistic
    m = Logistic(["edge"])
    m.mu, m.sd, m.w, m.b = np.zeros(1), np.ones(1), np.array([60.0]), -3.0
    return OccupancyModel(m, m, ["edge"])


def train(stems, use=None):
    X, y, hb = zip(*(collect(s, use=use) for s in stems))
    X, y, hb = np.concatenate(X), np.concatenate(y), np.concatenate(hb)
    return OccupancyModel(use=use).fit(X, y, hb), (X, y, hb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+", help="clip paths without extension (video .mp4 + labels .json)")
    ap.add_argument("-o", "--out", default="models/default.json")
    a = ap.parse_args()
    model, (X, y, hb) = train(a.clips)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(a.out)
    print(f"trained on {len(y)} bay-frames ({y.mean():.0%} occupied); weights:")
    for name, w in zip(model.full.names, model.full.w):
        print(f"  {name:8s} {w:+.2f}")


if __name__ == "__main__":
    main()
