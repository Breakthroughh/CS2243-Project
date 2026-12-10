"""Figures locating the two noise regions where looping changes the denoiser (LIBERO-Long held-out diagnostic).
usage: cw_figs.py <step_error.csv> <out dir>"""
import csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = list(csv.DictReader(open(sys.argv[1])))
out = sys.argv[2]
k = np.array([int(x["k"]) for x in r])
snr = np.array([float(x["snr"]) for x in r])
m = np.array([[float(x[f"mse_loop_{i}"]) for i in range(1, 5)] for x in r])  # [K, R] noise-prediction MSE
K = slice(0, 96)  # last steps: SNR ~ 0, clean-action error is dominated by division by SNR

def smooth(y, w=5):
    pad = np.pad(y, w // 2, mode="edge")
    return np.convolve(pad, np.ones(w) / w, mode="valid")

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f9e89", "#191919", "#666666", "#e6e6e6"
LOW, MID = (0, 11), (32, 63)
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})

def bands(ax, labels=False):
    for (a, b), name in ((LOW, "low-noise\nregion"), (MID, "mid-noise\nregion")):
        ax.axvspan(a - .5, b + .5, color="#f1f1f1", lw=0, zorder=0)
        if labels:
            ax.text((a + b) / 2, ax.get_ylim()[1] * .97, name, ha="center", va="top", color=MUTED, fontsize=10)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)

# Figure 1: relative reduction, and which loop it comes from.
rel = 100 * (m[:, 0] - m[:, 3]) / m[:, 0]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"hspace": .12})
a1.plot(k[K], rel[K], "o", ms=3, color=BLUE, alpha=.3)
a1.plot(k[K], smooth(rel)[K], color=BLUE, lw=2)
a1.axhline(0, color=MUTED, lw=.8)
a1.set_ylim(-2, 6.5)
a1.set_ylabel("held-out error removed,\nloop 1 → loop 4 (%)")
bands(a1, labels=True)
a1.set_title("Looping changes the denoiser in two separate noise regions (LIBERO-Long)", loc="left", color=INK,
             fontsize=13)
for j, (c, name) in enumerate(((BLUE, "loop 1 → 2"), (ORANGE, "loop 2 → 3"), (AQUA, "loop 3 → 4"))):
    inc = smooth(100 * (m[:, j] - m[:, j + 1]) / m[:, 0])
    a2.plot(k[K], inc[K], color=c, lw=2, label=name)
a2.axhline(0, color=MUTED, lw=.8)
a2.set_ylim(-.7, 3.6)
a2.set_ylabel("error removed by each\nextra loop (%)")
a2.set_xlabel("denoising step k   (0 = cleanest, 99 = pure noise)")
a2.legend(frameon=False, loc="upper right", fontsize=10)
bands(a2)
fig.savefig(f"{out}/cw_fig1_loop_gain.png", dpi=180, bbox_inches="tight", facecolor="white")

# Figure 2: the same gain in two units: clean-action error, and KL-weighted error.
x0 = m / snr[:, None]                       # [K, R] clean-action MSE implied by the noise MSE
w = np.array([float(x["weight"]) for x in r])
gain_x0 = smooth(x0[:, 0] - x0[:, 3])
gain_kl = w * (m[:, 0] - m[:, 3])
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"hspace": .12})
a1.plot(k[:84], 1e4 * gain_x0[:84], color=ORANGE, lw=2)
a1.axhline(0, color=MUTED, lw=.8)
a1.set_ylim(-1, 10)
a1.set_ylabel("clean-action error removed\n(×10⁻⁴, normalised units²)")
bands(a1, labels=True)
a1.set_title("Loop gain by step: in action error (top), in the sampling bound (bottom)", loc="left", color=INK, fontsize=13)
a2.bar(k[:84], 100 * gain_kl[:84] / gain_kl[K].sum(), color=BLUE, width=.8)
a2.set_ylabel("share of KL-weighted\nerror removed (%)")
a2.set_xlabel("denoising step k   (0 = cleanest, 99 = pure noise)")
bands(a2)
fig.savefig(f"{out}/cw_fig2_units.png", dpi=180, bbox_inches="tight", facecolor="white")

print("peak rel", k[np.argmax(smooth(rel)[20:96]) + 20], "peak x0 gain", k[np.argmax(gain_x0[:96])],
      "KL share k<12 %.1f" % (100 * gain_kl[:12].sum() / gain_kl[K].sum()),
      "KL share 32-63 %.1f" % (100 * gain_kl[32:64].sum() / gain_kl[K].sum()),
      "x0 share 32-63 %.1f" % (100 * (x0[32:64, 0] - x0[32:64, 3]).sum() / (x0[K, 0] - x0[K, 3]).sum()),
      "x0 share k<12 %.1f" % (100 * (x0[:12, 0] - x0[:12, 3]).sum() / (x0[K, 0] - x0[K, 3]).sum()))
