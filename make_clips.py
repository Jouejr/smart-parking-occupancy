"""Synthetic fixed-camera car-park clips with KNOWN occupancy for every bay and frame.

One clip = one simulated day (07:00-19:00), one frame every `--step` minutes,
seen by an angled camera. What changes over the day:
  * cars arrive and leave following a realistic daily curve (morning rush, full
    midday, evening exit); a car takes a frame or two to pull in or back out
  * cars driving along the aisle without parking, and people walking across bays
  * the sun: brightness, colour, and shadow direction/length; passing cloud
    shadows; overcast spells
  * camera shake (wind), sensor noise and video compression
What is hard on purpose: grey and black cars close to the asphalt colour, oil
stains and faded paint in empty bays, shadows from cars and a tree falling into
neighbouring bays.

    python make_clips.py -o synthetic            # 4 scenes x 1 day each
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

G = 20                       # rendering resolution on the ground: 20 px per metre
BAY_W, BAY_D = 2.5, 5.0
CAR_COLOURS = [(200, 200, 205), (40, 40, 45), (235, 235, 235), (120, 120, 125), (30, 30, 150),
               (140, 60, 20), (60, 90, 60), (90, 90, 95), (25, 110, 180), (70, 70, 75)]   # BGR

SCENES = {
    # name: (bays per row, camera trapezoid as fractions of the frame, seed)
    "lot_a": (12, [(0.16, 0.20), (0.86, 0.17), (1.02, 0.96), (-0.02, 0.98)], 1),
    "lot_b": (10, [(0.22, 0.12), (0.80, 0.14), (0.96, 0.92), (0.05, 0.88)], 2),
    "lot_c": (14, [(0.05, 0.28), (0.97, 0.22), (0.92, 0.99), (0.10, 0.95)], 3),
    "lot_d": (8, [(0.25, 0.18), (0.78, 0.20), (0.90, 0.97), (0.12, 0.95)], 4),
}


def lot_geometry(n):
    """Two rows of n bays facing a 6 m aisle. Returns lot size (m) and bay rectangles (m)."""
    x0, W = 3.0, n * BAY_W + 6.0
    rows = []
    for r, y in enumerate((2.5, 2.5 + BAY_D + 6.0)):
        for i in range(n):
            rows.append((f"{'AB'[r]}{i + 1}", x0 + i * BAY_W, y, r))
    return (W, 2.5 + 2 * BAY_D + 6.0 + 3.0), rows


def noise_field(rng, h, w, scale, amp):
    small = rng.normal(0, 1, (max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * amp


def render_ground(rng, lot_m, bays):
    """Static ground: asphalt with texture, stains and patches, painted bay lines, grass border."""
    W, H = int(lot_m[0] * G), int(lot_m[1] * G)
    base = rng.uniform(85, 115)
    img = np.full((H, W), base, np.float32) + noise_field(rng, H, W, 60, 7) + noise_field(rng, H, W, 6, 4)
    img += rng.normal(0, 4, (H, W)).astype(np.float32)
    for _ in range(int(rng.integers(3, 8))):                               # repaired patches
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.uniform(40, 200)), int(y + rng.uniform(30, 120))),
                      float(base + rng.uniform(-15, 12)), -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    for bid, bx, by, r in bays:                                            # oil stains in bays
        if rng.random() < 0.55:
            cx, cy = (bx + BAY_W / 2) * G + rng.normal(0, 6), (by + BAY_D * (0.35 if r == 0 else 0.65)) * G
            cv2.ellipse(img, (int(cx), int(cy)), (int(rng.uniform(6, 16)), int(rng.uniform(8, 22))),
                        float(rng.uniform(0, 180)), 0, 360, float(base - rng.uniform(15, 35)), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    bgr = cv2.merge([img, img * 1.0, img * 0.98])
    paint = rng.uniform(190, 235)
    for bid, bx, by, r in bays:                                            # bay lines (some faded)
        fade = rng.uniform(0.45, 1.0)
        col = tuple(float(c) * fade + base * (1 - fade) for c in (paint, paint, paint * 0.97))
        for x in (bx, bx + BAY_W):
            cv2.line(bgr, (int(x * G), int(by * G)), (int(x * G), int((by + BAY_D) * G)), col, 3, cv2.LINE_AA)
        yb = by if r == 0 else by + BAY_D
        cv2.line(bgr, (int(bx * G), int(yb * G)), (int((bx + BAY_W) * G), int(yb * G)), col, 3, cv2.LINE_AA)
    border = np.zeros((H, W), np.uint8)                                    # grass verge top and bottom
    border[: int(1.5 * G)] = 255
    border[H - int(1.5 * G):] = 255
    grass = np.dstack([45 + noise_field(rng, H, W, 4, 12), 95 + noise_field(rng, H, W, 4, 18),
                       60 + noise_field(rng, H, W, 4, 12)])
    bgr = np.where(border[..., None] > 0, grass, bgr)
    return np.clip(bgr, 0, 255).astype(np.float32)


def car_poly(cx, cy, ang, L, Wd):
    c, s = np.cos(ang), np.sin(ang)
    pts = np.float32([[-Wd / 2, -L / 2], [Wd / 2, -L / 2], [Wd / 2, L / 2], [-Wd / 2, L / 2]])
    R = np.float32([[c, -s], [s, c]])
    return (pts @ R.T + [cx, cy]) * G


def draw_car(img, shadow, car, sun):
    """Top view of a car (body, glass, roof) plus its shadow on the shadow layer."""
    cx, cy, ang, L, Wd, col = car["cx"], car["cy"], car["ang"], car["L"], car["W"], car["col"]
    body = car_poly(cx, cy, ang, L, Wd)
    if sun is not None:
        cv2.fillPoly(shadow, [(body + sun).astype(np.int32)], 1.0, cv2.LINE_AA)
    cv2.fillConvexPoly(img, body.astype(np.int32), [float(c) for c in col], cv2.LINE_AA)
    dark = [float(c) * 0.35 + 10 for c in col]
    g = car_poly(cx, cy, ang, L, Wd * 0.82)
    side = g[1] - g[0]
    along = lambda t: g[0] + (g[3] - g[0]) * (t + 0.5)                 # t in [-0.5, 0.5] along the car
    for a, b in ((0.18, 0.36), (-0.40, -0.30)):                          # windscreen, rear window
        q = np.float32([along(a), along(a) + side, along(b) + side, along(b)])
        cv2.fillConvexPoly(img, q.astype(np.int32), dark, cv2.LINE_AA)
    roof = car_poly(cx, cy, ang, L * 0.32, Wd * 0.7)
    cv2.fillConvexPoly(img, roof.astype(np.int32), [min(255.0, float(c) * 1.12 + 8) for c in col], cv2.LINE_AA)


def schedule(rng, n_bays, times, step_s, manoeuvre_s=20.0, activity=1.0):
    """Per bay and frame: 0 = no car, 1 = parked, in between = pulling in or backing out
    (the share of the way in). Arrivals and departures follow a daily demand curve."""
    hrs = times / 60.0
    demand = np.clip(0.08 + 0.85 * np.exp(-((hrs - 12.0) / 3.6) ** 2) + 0.06 * np.sin(hrs), 0.03, 0.97)
    k = max(1, int(round(manoeuvre_s / step_s)))          # frames a manoeuvre takes
    per_frame = activity * step_s / 120.0                 # rates were tuned for 2-minute frames
    prog = np.zeros((len(times), n_bays), np.float32)
    phase = np.where(rng.random(n_bays) < demand[0], 1.0, 0.0)
    moving = np.zeros(n_bays)                             # +1 arriving, -1 leaving, 0 still
    for t in range(len(times)):
        for b in range(n_bays):
            if moving[b] == 0:
                p_arr = 0.06 * per_frame * demand[t] / (1 - demand[t] + 0.05)
                p_dep = 0.06 * per_frame * (1 - demand[t]) / (demand[t] + 0.05)
                if phase[b] == 1 and rng.random() < p_dep:
                    moving[b] = -1
                elif phase[b] == 0 and rng.random() < p_arr:
                    moving[b] = 1
            if moving[b] != 0:
                phase[b] = np.clip(phase[b] + moving[b] / (k + 1), 0, 1)
                if phase[b] in (0.0, 1.0):
                    moving[b] = 0
            prog[t, b] = phase[b]
    return prog


def make_clip(name, out_dir, step_s=120, size=(960, 540), seed_offset=0, overcast=False,
              start_h=7.0, end_h=19.0, tag=None, activity=1.0, stress=False):
    n, trap, seed = SCENES[name]
    rng = np.random.default_rng(seed * 1000 + seed_offset)
    lot_m, bays = lot_geometry(n)
    ground = render_ground(rng, lot_m, bays)
    Hg, Wg = ground.shape[:2]
    w, h = size
    cam = np.float32([[x * w, y * h] for x, y in trap])
    Hcam = cv2.getPerspectiveTransform(np.float32([[0, 0], [Wg, 0], [Wg, Hg], [0, Hg]]), cam)
    times = np.arange(start_h * 60, end_h * 60, step_s / 60.0, dtype=np.float32)
    prog = schedule(rng, len(bays), times, step_s, activity=activity)
    video_mode = step_s < 30                     # real-time-like: people and cars move smoothly
    walkers, traffic = [], []
    cars = [None] * len(bays)
    tree = (rng.uniform(0.2, 0.8) * lot_m[0], 0.6)                         # a tree on the top verge
    clouds = [(rng.uniform(-20, lot_m[0]), rng.uniform(0, lot_m[1]), rng.uniform(6, 14)) for _ in range(3)]
    wind = rng.uniform(-0.4, 0.4, 2)
    tag = tag or name
    vw = cv2.VideoWriter(str(out_dir / f"{tag}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    gt = []
    poly_img = []
    for bid, bx, by, r in bays:
        # corners in the order: entrance-left, entrance-right, back-right, back-left, as seen
        # from the aisle; row A faces down onto the aisle, row B faces up
        if r == 0:
            g = [[bx, by + BAY_D], [bx + BAY_W, by + BAY_D], [bx + BAY_W, by], [bx, by]]
        else:
            g = [[bx + BAY_W, by], [bx, by], [bx, by + BAY_D], [bx + BAY_W, by + BAY_D]]
        poly_img.append(cv2.perspectiveTransform(np.float32([g]) * G, Hcam)[0])
    overcast_until = -1
    for t, tm in enumerate(times):
        hrs = tm / 60.0
        elev = np.clip(np.sin(np.pi * (hrs - 6.0) / 13.0), 0.05, 1)       # sun elevation proxy
        if overcast or (rng.random() < 0.01 * step_s / 120 and t > overcast_until):
            overcast_until = t + int(rng.integers(10, 40) * 120 / step_s) if not overcast else len(times)
        cloudy = overcast or t < overcast_until
        sun_strength = 0.0 if cloudy else 0.55 * elev ** 0.5
        az = np.pi * (hrs - 7.0) / 12.0                                     # east -> west
        slen = (0.9 / max(elev, 0.15)) * G * 0.5
        sun = np.float32([np.cos(az) * slen, 0.35 * slen + np.sin(az) * slen * 0.3])
        img = ground.copy()
        shadow = np.zeros((Hg, Wg), np.float32)
        # parked cars, and cars pulling in or backing out (offset towards the aisle)
        for b, (bid, bx, by, r) in enumerate(bays):
            if prog[t, b] > 0 and cars[b] is None:
                cars[b] = {"cx": bx + BAY_W / 2 + rng.normal(0, 0.18), "cy": by + BAY_D / 2 + rng.normal(0, 0.25),
                           "ang": rng.normal(0, 0.05), "L": rng.uniform(3.9, 4.9), "W": rng.uniform(1.7, 1.95),
                           "col": CAR_COLOURS[int(rng.integers(len(CAR_COLOURS)))],
                           "swing": rng.choice([-1, 1]) * rng.uniform(0.3, 0.6)}
            if cars[b] is not None:
                c = dict(cars[b])
                out = 1.0 - prog[t, b]                                      # 0 parked ... 1 outside
                c["cy"] += (1 if r == 0 else -1) * out * 3.8
                c["ang"] += out * c["swing"]
                draw_car(img, shadow, c, None if cloudy else sun)
            if prog[t, b] == 0:
                cars[b] = None
        # through traffic in the aisle and pedestrians (they move smoothly in video mode)
        aisle_y = 2.5 + BAY_D + 3.0
        if video_mode:
            if rng.random() < 0.03 * step_s:
                d = rng.choice([-1, 1])
                traffic.append({"cx": -3.0 if d > 0 else lot_m[0] + 3, "cy": aisle_y + rng.normal(0, 0.4),
                                "ang": np.pi / 2 * d, "L": rng.uniform(4, 4.8), "W": 1.8, "v": d * 3.5,
                                "col": CAR_COLOURS[int(rng.integers(len(CAR_COLOURS)))]})
            if rng.random() < (0.12 if stress else 0.06) * step_s:
                x0, y0 = rng.uniform(0, lot_m[0]), rng.choice([0.5, lot_m[1] - 0.5])
                ang = rng.uniform(-0.6, 0.6) + (np.pi / 2 if y0 < 1 else -np.pi / 2)
                walkers.append([x0, y0, 1.3 * np.cos(ang), 1.3 * np.sin(ang),
                                [float(v) for v in rng.uniform(20, 220, 3)], 0])
            for c in traffic:
                c["cx"] += c["v"] * step_s
            traffic = [c for c in traffic if -6 < c["cx"] < lot_m[0] + 6]
            for wk in walkers:
                if wk[5] > 0:                          # standing still (stress: loading a boot, chatting)
                    wk[5] -= step_s
                    continue
                wk[0] += wk[2] * step_s
                wk[1] += wk[3] * step_s
                if stress and rng.random() < 0.04 * step_s:
                    wk[5] = rng.uniform(15, 60)
            walkers = [wk for wk in walkers if 0 <= wk[1] <= lot_m[1] and -2 < wk[0] < lot_m[0] + 2]
            now_cars, now_people = traffic, [(wk[0], wk[1], wk[4]) for wk in walkers]
        else:
            now_cars = [{"cx": rng.uniform(0, lot_m[0]), "cy": aisle_y + rng.normal(0, 0.6), "ang": np.pi / 2,
                         "L": rng.uniform(4, 4.8), "W": 1.8, "col": CAR_COLOURS[int(rng.integers(len(CAR_COLOURS)))]}
                        for _ in range(int(rng.poisson(0.5)))]
            now_people = [(rng.uniform(0, lot_m[0]), rng.uniform(2, lot_m[1] - 2),
                           [float(v) for v in rng.uniform(20, 220, 3)]) for _ in range(int(rng.poisson(0.8)))]
        for c in now_cars:
            draw_car(img, shadow, c, None if cloudy else sun)
        for px, py, col in now_people:
            px, py = px * G, py * G
            cv2.ellipse(img, (int(px), int(py)), (7, 5), 30.0, 0, 360, col, -1, cv2.LINE_AA)
            cv2.circle(img, (int(px), int(py)), 3, (40, 60, 90), -1)
            if not cloudy:
                cv2.ellipse(shadow, (int(px + sun[0] * 0.8), int(py + sun[1] * 0.8)), (8, 4), 0, 0, 360, 1.0, -1)
        # tree shadow (moves with the sun) and drifting cloud shadows
        if not cloudy:
            tx, ty = tree[0] * G + sun[0] * 3, tree[1] * G + sun[1] * 3
            cv2.circle(shadow, (int(tx), int(ty)), int(4.2 * G), 0.8, -1, cv2.LINE_AA)
        shadow = cv2.GaussianBlur(np.clip(shadow, 0, 1), (0, 0), 3)
        light = np.ones((Hg, Wg), np.float32)
        for k, (cx, cy, rad) in enumerate(clouds):
            cx = (cx + wind[0] * 2.0 * t * step_s / 120) % (lot_m[0] + 30) - 15
            cy = (cy + wind[1] * 2.0 * t * step_s / 120) % (lot_m[1] + 20) - 10
            blob = np.zeros((Hg // 8, Wg // 8), np.float32)
            cv2.circle(blob, (int(cx * G / 8), int(cy * G / 8)), int(rad * G / 8), 1.0, -1)
            blob = cv2.resize(cv2.GaussianBlur(blob, (0, 0), rad * G / 24), (Wg, Hg))
            if not cloudy:
                light -= 0.25 * blob
        lvl = (0.45 + 0.55 * elev) * (0.75 if cloudy else 1.0) * (1.0 + sun_strength * 0.25)
        light = light * lvl * (1 - sun_strength * 0.75 * shadow)
        warm = np.float32([1.0 - 0.12 * (1 - elev), 1.0 - 0.04 * (1 - elev), 1.0 + 0.10 * (1 - elev)])
        img = img * light[..., None] * warm
        # camera: perspective view with a little shake, then blur, noise and compression
        jit = cam + rng.normal(0, 2.0 if stress else 0.7, cam.shape).astype(np.float32)
        Hj = cv2.getPerspectiveTransform(np.float32([[0, 0], [Wg, 0], [Wg, Hg], [0, Hg]]), jit)
        frame = cv2.warpPerspective(np.clip(img, 0, 255).astype(np.uint8), Hj, (w, h),
                                    flags=cv2.INTER_AREA, borderValue=(70, 80, 75))
        frame = cv2.GaussianBlur(frame, (0, 0), 0.6)
        frame = np.clip(frame + rng.normal(0, 7 if stress else 3, frame.shape), 0, 255).astype(np.uint8)
        if stress:                                       # heavier compression, like a cheap camera
            frame = cv2.imdecode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 35])[1], 1)
        vw.write(frame)
        # ground truth: occupied = a car is parked in the bay. A car half-way in or out
        # (pulling in / backing out this frame) does not count yet / any more.
        gt.append([bool(prog[t, b] >= 1.0) for b in range(len(bays))])
        if t == len(times) // 2:
            cv2.imwrite(str(out_dir / f"{tag}_mid.jpg"), frame)
    vw.release()
    labels = {"scene": name, "step_s": step_s, "times_min": times.tolist(),
              "image_size": [w, h],
              "calibration": {"image": cam.tolist(),
                              "ground_m": [[0, 0], [lot_m[0], 0], [lot_m[0], lot_m[1]], [0, lot_m[1]]]},
              "bays": [{"id": bays[i][0], "poly": np.round(poly_img[i], 2).tolist()} for i in range(len(bays))],
              "occupied": gt}
    (out_dir / f"{tag}.json").write_text(json.dumps(labels))
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--outdir", default="synthetic")
    ap.add_argument("--step", type=float, default=120, help="seconds between frames (120 = time-lapse day)")
    ap.add_argument("--hours", type=float, nargs=2, default=[7, 19], help="start and end hour")
    ap.add_argument("--scenes", nargs="*", default=list(SCENES))
    ap.add_argument("--seed", type=int, default=0, help="new seed = new day with the same lot")
    ap.add_argument("--overcast", action="store_true")
    ap.add_argument("--prefix", default="", help="file name prefix, e.g. day2_")
    ap.add_argument("--activity", type=float, default=1.0, help="x more arrivals/departures (busy hour)")
    ap.add_argument("--stress", action="store_true", help="people lingering in bays, more shake, noise, compression")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for s in a.scenes:
        lab = make_clip(s, out, a.step, seed_offset=a.seed, overcast=a.overcast,
                        start_h=a.hours[0], end_h=a.hours[1], tag=a.prefix + s, activity=a.activity,
                        stress=a.stress)
        occ = np.array(lab["occupied"])
        print(f"{a.prefix + s}: {len(occ)} frames, {occ.shape[1]} bays, mean occupancy {occ.mean():.0%}")


if __name__ == "__main__":
    main()
