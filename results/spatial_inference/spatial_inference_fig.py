"""Slide figure: LIBERO-Spatial inference-time loop count on one frozen looped checkpoint. usage: <script> <out dir>"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = ["Plain DiT\n(6 blocks)", "Looped\n1 loop", "Looped\nschedule", "Looped\n4 loops"]
WINS, N = np.array([435, 446, 446, 451]), 500  # plain DiT: run baseline-dit (exp/dit-baseline), 91k training steps
TIME = np.array([8 / 10.43, 0.97, 1.08, 1.88])  # plain DiT: 8 actions / its control rate    # s per action chunk, single episode, 100 denoising steps
BLOCKS = np.array([6.0, 6.0, 6.6, 12.0])    # transformer blocks per denoising call
COLORS = ["#8a8a8a", "#2a78d6", "#eb6834", "#1f9e89"]  # grey = separately trained reference model
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

p = WINS / N
z = 1.96  # Wilson 95% interval
centre = (p + z * z / (2 * N)) / (1 + z * z / N)
half = z * np.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / (1 + z * z / N)

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 5), gridspec_kw={"wspace": .32})
x = np.arange(4)

for i in range(4):
    a1.errorbar(x[i], 100 * centre[i], yerr=100 * half[i], color=COLORS[i], lw=2, capsize=5)
    a1.plot(x[i], 100 * p[i], "o", ms=11, color=COLORS[i], mec="white", mew=2)
    a1.text(x[i], 100 * (centre[i] + half[i]) + .5, f"{100 * p[i]:.1f}%", ha="center", color=INK, fontweight="bold")
a1.set_ylim(80, 100)
a1.set_xlim(-.6, 3.6)
a1.set_ylabel("success rate (%)")
a1.set_title("Success: differences within noise", loc="left", color=INK, fontsize=13)

a2.bar(x, TIME, color=COLORS, width=.62)
for i in range(4):
    a2.text(x[i], TIME[i] + .04, f"{TIME[i]:.2f} s\n{TIME[i] / TIME[1]:.2f}×", ha="center", color=INK, fontweight="bold")
a2.set_ylim(0, 2.4)
a2.set_ylabel("inference time per action chunk (s)")
a2.set_title("Time (× relative to 1 loop)", loc="left", color=INK, fontsize=13)

a3.bar(x, BLOCKS, color=COLORS, width=.62)
for i in range(4):
    a3.text(x[i], BLOCKS[i] + .25, f"{BLOCKS[i]:g}", ha="center", color=INK, fontweight="bold")
a3.set_ylim(0, 14.5)
a3.set_ylabel("transformer blocks per denoising call")
a3.set_title("Compute: 6.6 vs 12 blocks", loc="left", color=INK, fontsize=13)

for ax in (a1, a2, a3):
    ax.set_xticks(x, ARMS, fontsize=10.5)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
fig.suptitle("LIBERO-Spatial: one looped checkpoint (trained with 4 loops) at three inference settings, and a plain DiT",
             x=.06, ha="left", color=INK, fontsize=15, y=1.10)
fig.text(.06, .94, "Schedule = 4 loops on the 10 lowest-noise denoising steps, 1 loop on the other 90.   "
         "500 episodes per setting; success bars are 95% intervals.\n"
         "Plain DiT (grey) is a separately trained model from an earlier run (91k training steps vs 35k), "
         "so its success and timing are indicative only.", color=MUTED, fontsize=11, ha="left")
fig.savefig(f"{sys.argv[1]}/spatial_inference.png", dpi=200, bbox_inches="tight", facecolor="white")
print((100 * (centre - half)).round(1), (100 * (centre + half)).round(1))
