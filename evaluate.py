"""Score the occupancy counter on labelled clips, with ablations.

Training clips and test clips are kept apart: the default model is trained on
lots A and B (day 1) and tested on
  * lots C and D       - lots and camera angles it has never seen
  * lots A and B day 2 - the same cameras on a new day (new cars, new weather)
  * an overcast day    - no shadows, flat light

Metrics per clip (every bay in every frame):
  accuracy      share of bay-frames right
  steady        accuracy leaving out the moments around a true change (+-24 s, at least
                one frame): while a car is pulling in or backing out the label is a
                matter of convention, so this shows how often the counter is wrong
                when nothing is happening
  F1            for "occupied"
  count error   mean |reported - true| number of occupied bays per frame
  flicker       reported state changes / true state changes (1.0 is ideal)
  delay         mean time from a true change to the reported change (seconds)

    python evaluate.py synthetic_train/ synthetic_test/
"""
import argparse
from pathlib import Path

import numpy as np

from park.features import FEATURES
from park.occupancy import OccupancyCounter, Smoothing
from train import frames, load_labelled, train


def run_clip(stem, model, **kw):
    layout, occ, step_s, video = load_labelled(stem)
    sm = kw.pop("smoothing", None)
    c = OccupancyCounter(layout, model, step_s, smoothing=sm, **kw)
    pred = np.array([c.update(f)[0] for f in frames(video)])
    return pred, occ[: len(pred)], step_s


def score(pred, occ, step_s=1.0):
    tp = (pred & occ).sum()
    fp = (pred & ~occ).sum()
    fn = (~pred & occ).sum()
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    true_flips = (occ[1:] != occ[:-1]).sum()
    pred_flips = (pred[1:] != pred[:-1]).sum()
    delays = []
    for b in range(occ.shape[1]):
        for t in np.where(occ[1:, b] != occ[:-1, b])[0] + 1:
            later = np.where(pred[t:, b] == occ[t, b])[0]
            if len(later):
                delays.append(later[0])
    win = max(1, int(round(24.0 / step_s)))
    near = np.zeros_like(occ)
    for b in range(occ.shape[1]):
        for t in np.where(occ[1:, b] != occ[:-1, b])[0] + 1:
            near[max(0, t - win):t + win + 1, b] = True
    steady = float((pred == occ)[~near].mean()) if (~near).any() else float("nan")
    return {"acc": float((pred == occ).mean()), "steady": steady, "f1": float(f1),
            "count": float(np.abs(pred.sum(1) - occ.sum(1)).mean()),
            "flicker": float(pred_flips / max(1, true_flips)),
            "delay": float(np.mean(delays)) * step_s if delays else 0.0}


def table(rows, title):
    print(f"\n{title}\n")
    print("| Clip | Accuracy | Steady accuracy | F1 (occupied) | Count error (bays) | Flicker | Delay (s) |")
    print("|---|---|---|---|---|---|---|")
    for name, s in rows:
        d = "" if s["delay"] != s["delay"] else f"{s['delay']:.0f}"
        print(f"| {name} | {100 * s['acc']:.1f}% | {100 * s['steady']:.2f}% | {s['f1']:.3f} | {s['count']:.2f} | "
              f"{s['flicker']:.2f} | {d} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_dir")
    ap.add_argument("test_dir")
    ap.add_argument("--quick", action="store_true", help="main table only, no ablations")
    a = ap.parse_args()
    tr = sorted(str(p.with_suffix("")) for p in Path(a.train_dir).glob("*.json"))
    te = sorted(str(p.with_suffix("")) for p in Path(a.test_dir).glob("*.json"))
    model, _ = train(tr)
    rows, allp, allo = [], [], []
    for s in te:
        p, o, st = run_clip(s, model)
        rows.append((Path(s).name, score(p, o, st)))
        allp.append(p.ravel())
        allo.append(o.ravel())
    P, O = np.concatenate(allp), np.concatenate(allo)
    tot = score(P.reshape(-1, 1), O.reshape(-1, 1))
    tot["count"] = float(np.mean([r[1]["count"] for r in rows]))
    tot["steady"] = float(np.mean([r[1]["steady"] for r in rows]))
    tot["flicker"] = float(np.mean([r[1]["flicker"] for r in rows]))
    tot["delay"] = float("nan")
    rows.append(("**All test clips**", tot))
    table(rows, "Full pipeline (trained on " + ", ".join(Path(t).name for t in tr) + ")")
    if a.quick:
        return
    edges = [f for f in FEATURES if not f.startswith("bg_")]
    ablations = [
        ("Full pipeline", {}, None),
        ("No temporal smoothing", {"smooth": False}, None),
        ("No motion hold", {"smoothing": Smoothing(motion_hold=2.0)}, None),
        ("Edge/texture only (no background model)", {"use_background": False}, edges),
        ("Background model only", {}, ["bg_diff", "bg_edge"]),
    ]
    out = []
    for name, kw, use in ablations:
        m = model if use is None else train(tr, use=use)[0]
        ps, os_ = [], []
        sc = []
        for s in te:
            p, o, st = run_clip(s, m, **dict(kw))
            sc.append(score(p, o, st))
            ps.append(p.ravel())
            os_.append(o.ravel())
        agg = score(np.concatenate(ps).reshape(-1, 1), np.concatenate(os_).reshape(-1, 1))
        for k in ("count", "flicker", "steady"):
            agg[k] = float(np.mean([x[k] for x in sc]))
        agg["delay"] = float("nan")
        out.append((name, agg))
    table(out, "Ablations (all test clips together)")


if __name__ == "__main__":
    main()
