"""Report which bays are occupied, frame by frame, and log occupancy over the day.

    python run.py carpark.mp4 --bays bays.json                 # video, analysed at 1 frame/s
    python run.py carpark.mp4 --bays bays.json --every-s 5      # one frame every 5 s
    python run.py photos/ --bays bays.json --step-s 300 --start 07:00   # time-lapse photos (sorted by name)
    python run.py lapse.mp4 --bays bays.json --frame-s 60 --every-s 60 # time-lapse video, 1 frame = 1 minute

Writes to output/ (or -o):
    annotated.mp4         bays drawn green (free) / red (occupied), with the count
    occupancy.csv         time, occupied, free, rate, then one column per bay (1 = occupied)
    occupancy_chart.png   occupancy rate over time + how busy each bay was (stretch goal)
"""
import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from park.chart import occupancy_chart
from park.classify import OccupancyModel
from park.geometry import load_layout
from park.occupancy import OccupancyCounter

HERE = Path(__file__).parent


def source(path, every_s, step_s, frame_s=None):
    """Yield (seconds since start, frame) from a video or a folder of images."""
    p = Path(path)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        for i, f in enumerate(files):
            img = cv2.imread(str(f))
            if img is not None:
                yield i * step_s, img
        return
    cap = cv2.VideoCapture(str(p))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if frame_s:                       # time-lapse video: each frame is frame_s real seconds apart
        fps = 1.0 / frame_s
    every = max(1, int(round(every_s * fps)))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield i / fps, f
        i += 1


def draw(frame, layout, state, text):
    out = frame.copy()
    over = frame.copy()
    for b, occ in zip(layout.bays, state):
        col = (40, 40, 230) if occ else (60, 200, 60)
        cv2.fillPoly(over, [b.poly.astype(np.int32)], col)
        cv2.polylines(out, [b.poly.astype(np.int32)], True, col, 2, cv2.LINE_AA)
    out = cv2.addWeighted(over, 0.28, out, 0.72, 0)
    cv2.rectangle(out, (0, 0), (12 * len(text) + 20, 40), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="video file, or folder of time-lapse images")
    ap.add_argument("--bays", required=True, help="bays.json from define_bays.py")
    ap.add_argument("--model", default=str(HERE / "models" / "default.json"))
    ap.add_argument("--every-s", type=float, default=1.0, help="video: analyse one frame every N seconds")
    ap.add_argument("--step-s", type=float, default=60.0, help="image folder: seconds between photos")
    ap.add_argument("--frame-s", type=float, default=None,
                    help="time-lapse video: real seconds between its frames (default: 1/fps)")
    ap.add_argument("--start", default=None, help="clock time of the first frame, e.g. 07:00")
    ap.add_argument("-o", "--outdir", default="output")
    a = ap.parse_args()

    layout = load_layout(a.bays)
    model = OccupancyModel.load(a.model)
    if Path(a.input).is_dir():
        step = a.step_s
    else:
        fps = cv2.VideoCapture(a.input).get(cv2.CAP_PROP_FPS) or 25.0
        frame_s = a.frame_s or 1.0 / fps
        step = max(1, int(round(a.every_s / frame_s))) * frame_s     # real seconds between analysed frames
    counter = OccupancyCounter(layout, model, step)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = datetime.strptime(a.start, "%H:%M") if a.start else None
    writer, rows = None, []
    for sec, frame in source(a.input, a.every_s, a.step_s, a.frame_s):
        if frame.shape[1::-1] != tuple(layout.image_size):
            frame = cv2.resize(frame, tuple(layout.image_size), interpolation=cv2.INTER_AREA)
        state, prob, _, _ = counter.update(frame)
        clock = (t0 + timedelta(seconds=sec)).strftime("%H:%M:%S") if t0 else f"{sec:.0f}s"
        n = int(state.sum())
        text = f"{clock}  occupied {n}/{len(state)}  free {len(state) - n}"
        vis = draw(frame, layout, state, text)
        if writer is None:
            writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     10, vis.shape[1::-1])
        writer.write(vis)
        rows.append([clock, n, len(state) - n, round(n / len(state), 3)] + state.astype(int).tolist())
    if writer is None:
        raise SystemExit("no frames read")
    writer.release()
    with open(out / "occupancy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "occupied", "free", "rate"] + [b.id for b in layout.bays])
        w.writerows(rows)
    occupancy_chart(out / "occupancy.csv", out / "occupancy_chart.png")
    rates = [r[3] for r in rows]
    print(f"{len(rows)} frames; occupancy min {min(rates):.0%}, mean {np.mean(rates):.0%}, max {max(rates):.0%}")
    print(f"wrote {out / 'annotated.mp4'}, {out / 'occupancy.csv'}, {out / 'occupancy_chart.png'}")


if __name__ == "__main__":
    main()
