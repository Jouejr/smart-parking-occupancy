"""Per-bay measurements for one frame.

Every bay is warped to an upright patch of fixed size (see geometry.py), and
only its inner part is measured, so the painted lines never count.

Measurements (all chosen to survive changes in daylight):
  edge      share of edge pixels (Canny, thresholds scaled to the frame's
            brightness). A car has outlines, windows and a roof; asphalt is flat.
  grad      mean gradient strength divided by mean brightness (a softer edge measure)
  texture   spread of brightness inside the bay, again relative to brightness
  chroma    how far the bay's colour is from grey (asphalt is grey; many cars are not)
  bg_diff   difference from this bay's own "empty" picture, learned while the bay
            was judged empty (selective background update). Brightness changes are
            removed first by matching the patch's mean and spread to the template.
  bg_edge   edge pixels present now that were not in the empty picture
  motion    share of the bay that MOG2 marks as moving (used to hold a decision
            while something moves through the bay, not as an occupancy cue)
"""
import cv2
import numpy as np

from .geometry import patch_sizes, patch_transform

FEATURES = ["edge", "grad", "texture", "chroma", "bg_diff", "bg_edge"]


class BayMeasurer:
    def __init__(self, layout, margin=0.12, bg_rate=0.15, step_s=1.0, mog_memory_s=15.0):
        self.layout = layout
        self.sizes = patch_sizes(layout)
        self.M = [patch_transform(b, s) for b, s in zip(layout.bays, self.sizes)]
        self.margin = margin
        self.bg = [None] * len(layout.bays)          # empty-bay template per bay (float, gray)
        self.bg_edges = [None] * len(layout.bays)    # how often each pixel is an edge in the empty bay
        self.bg_rate = bg_rate
        # MOG2 remembers about mog_memory_s seconds, so a car that has just parked stops
        # counting as "moving" soon after it stops (its history is set in frames)
        history = max(3, int(round(mog_memory_s / step_s)))
        self.mog = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=25, detectShadows=True)
        w, h = layout.image_size
        self.masks = []
        for b in layout.bays:                         # bay masks in the frame, for MOG2
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [b.poly.astype(np.int32)], 1)
            self.masks.append(m.astype(bool))

    def _inner(self, patch):
        h, w = patch.shape[:2]
        mx, my = int(w * self.margin), int(h * self.margin * 0.6)
        return patch[my:h - my, mx:w - mx]

    def measure(self, frame):
        """Return (features: n_bays x len(FEATURES) array, motion: n_bays array, patches)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        fg = self.mog.apply(frame)
        moving = fg == 255                            # 127 = shadow, ignored
        level = float(np.median(gray)) + 1.0
        lo, hi = 0.35 * level, 0.9 * level            # Canny thresholds follow the light
        feats, motion, patches = [], [], []
        for i, (M, (pw, ph)) in enumerate(zip(self.M, self.sizes)):
            g = cv2.warpPerspective(gray, M, (pw, ph), flags=cv2.INTER_AREA)
            c = cv2.warpPerspective(lab, M, (pw, ph), flags=cv2.INTER_AREA)
            gi = self._inner(g).astype(np.float32)
            ci = self._inner(c).astype(np.float32)
            gb = cv2.GaussianBlur(gi, (3, 3), 0)
            mean = float(gb.mean()) + 1.0
            e = cv2.Canny(gb.astype(np.uint8), lo, hi)
            edge = float((e > 0).mean())
            gx, gy = cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1)
            grad = float(np.sqrt(gx * gx + gy * gy).mean()) / mean
            texture = float(gb.std()) / mean
            chroma = float(np.median(np.hypot(ci[..., 1] - 128, ci[..., 2] - 128)))
            bg_diff, bg_edge = 0.0, 0.0
            if self.bg[i] is not None:
                t = self.bg[i]
                # match brightness and contrast of the template to the current patch
                a = (gb - gb.mean()) / (gb.std() + 4.0)
                b = (t - t.mean()) / (t.std() + 4.0)
                bg_diff = float(np.abs(a - b).mean())
                known = cv2.dilate((self.bg_edges[i] > 0.2).astype(np.uint8), np.ones((3, 3), np.uint8))
                bg_edge = float(((e > 0) & (known == 0)).mean())
            feats.append([edge, grad, texture, chroma, bg_diff, bg_edge])
            motion.append(float(moving[self.masks[i]].mean()))
            patches.append((gb, e))
        return np.float32(feats), np.float32(motion), patches

    def update_background(self, patches, empty, motion, motion_max=0.05):
        """Selective update: learn a bay's empty picture only while it is judged empty and still."""
        for i, ((gb, e), is_empty, mv) in enumerate(zip(patches, empty, motion)):
            if not is_empty or mv > motion_max:
                continue
            ef = (e > 0).astype(np.float32)
            if self.bg[i] is None:
                self.bg[i] = gb.copy()
                self.bg_edges[i] = ef
            else:
                cv2.accumulateWeighted(gb, self.bg[i], self.bg_rate)
                cv2.accumulateWeighted(ef, self.bg_edges[i], self.bg_rate)

    def set_background(self, patches):
        """Take the current picture of every bay as its empty picture (the classic
        'background = what was there at the start' approach, used for comparison)."""
        for i, (gb, e) in enumerate(patches):
            self.bg[i] = gb.copy()
            self.bg_edges[i] = (e > 0).astype(np.float32)

    def has_background(self):
        return np.array([b is not None for b in self.bg])
