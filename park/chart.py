"""Stretch goal: a simple occupancy chart from the log written by run.py."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, GREY, INK = "#2f6db5", "#9aa3ad", "#2b2f36"


def occupancy_chart(csv_path, png_path, truth=None):
    """Top: share of bays occupied over time (and the true share, if given).
    Bottom: how much of the time each bay was occupied."""
    with open(csv_path) as f:
        rows = list(csv.reader(f))
    head, data = rows[0], rows[1:]
    t = [r[0] for r in data]
    rate = np.array([float(r[3]) for r in data])
    bays = head[4:]
    per_bay = np.array([[int(v) for v in r[4:]] for r in data]).mean(0)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), gridspec_kw={"height_ratios": [3, 2]})
    x = np.arange(len(t))
    if truth is not None:
        a1.plot(x, 100 * np.asarray(truth), color=GREY, lw=1.5, label="true")
    a1.plot(x, 100 * rate, color=BLUE, lw=2, label="counted")
    a1.set_ylim(0, 100)
    a1.set_ylabel("Bays occupied (%)")
    ticks = np.linspace(0, len(t) - 1, min(8, len(t))).astype(int)
    a1.set_xticks(ticks, [t[i][:5] if ":" in t[i] else t[i] for i in ticks])
    a1.set_title(f"Occupancy over time (peak {rate.max():.0%}, average {rate.mean():.0%})", color=INK, loc="left")
    if truth is not None:
        a1.legend(frameon=False, loc="upper right")
    a2.bar(np.arange(len(bays)), 100 * per_bay, color=BLUE, width=0.75)
    a2.set_xticks(np.arange(len(bays)), bays, fontsize=7, rotation=90 if len(bays) > 30 else 0)
    a2.set_ylim(0, 100)
    a2.set_ylabel("Time occupied (%)")
    a2.set_title("How busy each bay was", color=INK, loc="left")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e8eb", lw=0.8)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(png_path, dpi=110)
    plt.close(fig)
