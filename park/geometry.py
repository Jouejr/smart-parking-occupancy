"""Camera calibration and parking-bay regions.

Calibration is done once per camera: click 4 points on the ground whose real
positions (in metres) are known, e.g. the corners of a block of bays. That
gives a homography H from the image to a top-down ground plane. Every bay is
then cut out of the frame and warped to the same upright patch (a fixed number
of pixels per metre), so a bay far from the camera and a bay close to it look
the same size to the classifier.

Bays are stored in a small JSON file:
    {"image_size": [w, h],
     "calibration": {"image": [[x,y]x4], "ground_m": [[X,Y]x4]},
     "bays": [{"id": "A1", "poly": [[x,y]x4]}, ...]}      (image pixels, clockwise)
"""
import json
from dataclasses import dataclass, field

import cv2
import numpy as np

PATCH_PX_PER_M = 12          # rectified bay patch: 12 px per metre (2.5 x 5 m bay -> 30 x 60 px)


@dataclass
class Bay:
    id: str
    poly: np.ndarray          # 4x2 image points, clockwise from the bay's entrance-left corner


@dataclass
class Layout:
    image_size: tuple
    bays: list
    H: np.ndarray | None = None              # image -> ground (metres)
    calibration: dict = field(default_factory=dict)

    def to_json(self):
        return {"image_size": list(self.image_size), "calibration": self.calibration,
                "bays": [{"id": b.id, "poly": np.round(b.poly, 2).tolist()} for b in self.bays]}

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=1)


def calibrate(image_pts, ground_m):
    """Homography from 4 (or more) image points to their ground positions in metres."""
    src, dst = np.float32(image_pts), np.float32(ground_m)
    if len(src) == 4:
        return cv2.getPerspectiveTransform(src, dst)
    H, _ = cv2.findHomography(src, dst, 0)
    return H


def load_layout(path):
    with open(path) as f:
        j = json.load(f)
    bays = [Bay(b["id"], np.float32(b["poly"])) for b in j["bays"]]
    cal = j.get("calibration") or {}
    H = calibrate(cal["image"], cal["ground_m"]) if cal.get("image") else None
    return Layout(tuple(j["image_size"]), bays, H, cal)


def bay_size_m(bay, H):
    """Width (entrance side) and depth of a bay on the ground, in metres."""
    g = cv2.perspectiveTransform(bay.poly.reshape(1, -1, 2).astype(np.float32), H)[0]
    w = (np.linalg.norm(g[1] - g[0]) + np.linalg.norm(g[2] - g[3])) / 2
    d = (np.linalg.norm(g[3] - g[0]) + np.linalg.norm(g[2] - g[1])) / 2
    return float(w), float(d)


def patch_transform(bay, size_px):
    """Homography mapping the bay quadrilateral to an upright size_px = (w, h) patch."""
    w, h = size_px
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.getPerspectiveTransform(bay.poly.astype(np.float32), dst)


def patch_sizes(layout, default=(30, 60)):
    """Patch size per bay from its real size (if calibrated), else a default."""
    out = []
    for b in layout.bays:
        if layout.H is not None:
            w, d = bay_size_m(b, layout.H)
            out.append((max(12, int(round(w * PATCH_PX_PER_M))), max(24, int(round(d * PATCH_PX_PER_M)))))
        else:
            out.append(default)
    return out


def grid_row(p0, p1, p2, p3, n, prefix="A"):
    """Split one row of bays into n equal bays.

    p0-p1 is the entrance edge of the whole row (left to right as seen on the ground),
    p3-p2 the back edge. Splitting is done on the ground plane via a homography, so the
    bays stay equal in metres even under perspective."""
    quad = np.float32([p0, p1, p2, p3])
    unit = np.float32([[0, 0], [n, 0], [n, 1], [0, 1]])
    Hu = cv2.getPerspectiveTransform(unit, quad)
    bays = []
    for i in range(n):
        u = np.float32([[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]]])
        bays.append(Bay(f"{prefix}{i + 1}", cv2.perspectiveTransform(u, Hu)[0]))
    return bays
