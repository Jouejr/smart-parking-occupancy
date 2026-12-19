"""Frame-by-frame occupancy with temporal smoothing.

For every bay:
  1. the classifier gives a probability that a car is parked there;
  2. it is smoothed over time (exponential moving average with time constant tau_s);
  3. hysteresis: the bay turns occupied above 0.6 and empty again only below 0.4,
     so a probability hovering around 0.5 does not flicker;
  4. dwell time: a new state must hold for `dwell_s` seconds before it is reported;
  5. motion hold: while MOG2 sees something moving inside the bay (a person
     walking through, a car manoeuvring) the reported state is kept, for at most
     `max_hold_s` seconds.
The bay's empty picture (background) is updated only while it is reported empty,
confidently, and nothing moves in it.

Times are in seconds, so the same settings work for a 30 fps video and for a
time-lapse with one photo every few minutes (pass the real interval as step_s).
"""
from dataclasses import dataclass

import numpy as np

from .features import BayMeasurer


@dataclass
class Smoothing:
    tau_s: float = 6.0          # EMA time constant (a time-lapse with minutes between frames: ~no EMA)
    on: float = 0.6
    off: float = 0.4
    dwell_s: float = 8.0        # a new state must last this long (at least one frame)
    max_hold_s: float = 45.0    # longest a decision is frozen while something moves in the bay
    motion_hold: float = 0.2    # share of the bay moving that triggers a hold


class OccupancyCounter:
    def __init__(self, layout, model, step_s, smoothing=None, use_background=True, smooth=True):
        self.layout, self.model, self.step_s = layout, model, float(step_s)
        self.sm = smoothing or Smoothing()
        self.meas = BayMeasurer(layout, step_s=step_s)
        n = len(layout.bays)
        self.p_s = None
        self.state = np.zeros(n, bool)
        self.cand_since = np.zeros(n)          # seconds the opposite state has been wanted
        self.hold = np.zeros(n)
        self.use_background = use_background
        self.smooth = smooth
        self.t = 0

    def update(self, frame):
        X, motion, patches = self.meas.measure(frame)
        if self.t == 0 and self.model.no_bg is None and self.use_background:
            self.meas.set_background(patches)      # background-only model: start from frame 1
            X, motion, patches = self.meas.measure(frame)
        has_bg = self.meas.has_background() if self.use_background else np.zeros(len(X), bool)
        p = self.model.prob(X, has_bg)
        sm = self.sm
        if not self.smooth:
            self.state = p > 0.5
            self.p_s = p
        else:
            alpha = 1.0 - np.exp(-self.step_s / sm.tau_s)
            self.p_s = p if self.p_s is None else alpha * p + (1 - alpha) * self.p_s
            want = np.where(self.state, self.p_s > sm.off, self.p_s > sm.on)
            if self.t == 0:
                self.state = want.copy()
            moving = motion > sm.motion_hold
            self.hold = np.where(moving, self.hold + self.step_s, 0)
            frozen = moving & (self.hold <= sm.max_hold_s)
            changing = (want != self.state) & ~frozen
            self.cand_since = np.where(changing, self.cand_since + self.step_s, 0)
            flip = changing & (self.cand_since >= max(sm.dwell_s, self.step_s))
            self.state = np.where(flip, want, self.state)
            self.cand_since[flip] = 0
        if self.use_background:
            confident_empty = (~self.state) & (self.p_s < 0.25)
            self.meas.update_background(patches, confident_empty, motion)
        self.t += 1
        return self.state.copy(), self.p_s.copy(), X, motion
