"""Mark the parking bays once for a fixed camera (the one-time setup).

Interactive (opens a window on your computer):
    python define_bays.py first_frame.jpg -o bays.json
      click the 4 corners of a ROW of bays, in this order:
        1. entrance-left  2. entrance-right  3. back-right  4. back-left
      (entrance = the aisle side), then type how many bays the row has.
      keys:  r = next row   u = undo last row   s = save   q = quit

Scripted (no window), from a small rows file:
    python define_bays.py first_frame.jpg -o bays.json --rows rows.json
      rows.json: [{"prefix": "A", "n": 12, "corners": [[x,y],[x,y],[x,y],[x,y]]}, ...]

Calibration: the first row's corners are matched to its real size, n x bay
width by bay depth (default 2.5 x 5.0 m, change with --bay-size), which gives
the homography from the image to the ground in metres.
"""
import argparse
import json

import cv2
import numpy as np

from park.geometry import Layout, calibrate, grid_row


def build(image_size, rows, bay_w, bay_d):
    bays = []
    for r in rows:
        bays += grid_row(*r["corners"], r["n"], prefix=r["prefix"])
    first = rows[0]
    ground = [[0, 0], [first["n"] * bay_w, 0], [first["n"] * bay_w, bay_d], [0, bay_d]]
    cal = {"image": np.float32(first["corners"]).tolist(), "ground_m": ground}
    return Layout(tuple(image_size), bays, calibrate(cal["image"], cal["ground_m"]), cal)


def draw(img, layout_bays, pts):
    out = img.copy()
    for b in layout_bays:
        cv2.polylines(out, [b.poly.astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
        c = b.poly.mean(axis=0).astype(int)
        cv2.putText(out, b.id, tuple(c - [10, -5]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(out, tuple(int(v) for v in p), 5, (0, 0, 255), -1)
        cv2.putText(out, str(i + 1), (int(p[0]) + 6, int(p[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return out


def interactive(img, bay_w, bay_d):
    rows, pts = [], []
    win = "define bays: click 4 corners of a row (entrance-left, entrance-right, back-right, back-left)"

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        bays = []
        for r in rows:
            bays += grid_row(*r["corners"], r["n"], prefix=r["prefix"])
        cv2.imshow(win, draw(img, bays, pts))
        k = cv2.waitKey(30) & 0xFF
        if len(pts) == 4:
            n = int(input(f"Row {chr(65 + len(rows))}: how many bays? "))
            rows.append({"prefix": chr(65 + len(rows)), "n": n, "corners": [list(p) for p in pts]})
            pts.clear()
        elif k == ord("u") and rows:
            rows.pop()
        elif k == ord("s") and rows:
            break
        elif k == ord("q"):
            rows = []
            break
    cv2.destroyAllWindows()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frame", help="a frame from the fixed camera (image file or video)")
    ap.add_argument("-o", "--out", default="bays.json")
    ap.add_argument("--rows", help="rows file for scripted use (no window)")
    ap.add_argument("--bay-size", type=float, nargs=2, default=[2.5, 5.0], metavar=("WIDTH", "DEPTH"))
    a = ap.parse_args()
    img = cv2.imread(a.frame)
    if img is None:                                  # a video: take its first frame
        ok, img = cv2.VideoCapture(a.frame).read()
        if not ok:
            raise SystemExit(f"cannot read {a.frame}")
    if a.rows:
        with open(a.rows) as f:
            rows = json.load(f)
    else:
        rows = interactive(img, *a.bay_size)
    if not rows:
        raise SystemExit("nothing saved")
    layout = build(img.shape[1::-1], rows, *a.bay_size)
    layout.save(a.out)
    cv2.imwrite(a.out.rsplit(".", 1)[0] + "_check.jpg", draw(img, layout.bays, []))
    print(f"saved {len(layout.bays)} bays in {len(rows)} rows to {a.out} (check image next to it)")


if __name__ == "__main__":
    main()
