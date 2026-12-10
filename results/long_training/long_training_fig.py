"""Slide figure: LIBERO-Long held-out loss over training and final rollout success. usage: <script> <history.json> <out dir>
history.json: per run, the WandB rows that carry test metrics (keys _step, test/loss, test/loss_loop_4, test/mean_score)."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = json.load(open(sys.argv[1]))
RUNS = [("long-l4-deepsup-xsa", "4-loop tied (deep sup. + XSA)", "#2a78d6", "test/loss_loop_4"),
        ("long-untied-12", "12-block untied + deep supervision", "#eb6834", "test/loss_loop_4"),
        ("long-dit", "6-block plain DiT", "#1f9e89", "test/loss")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2.1, 1], "wspace": .22})
for i, (run, name, c, key) in enumerate(RUNS):
    rows = [r for r in H[run] if r.get(key) is not None]
    x, y = np.array([r["_step"] for r in rows]) / 1e3, np.array([r[key] for r in rows])
    a1.plot(x, y, "-o", color=c, lw=2, ms=4, label=name)
    score = next(r["test/mean_score"] for r in H[run] if r.get("test/mean_score") is not None)
    half = 1.96 * np.sqrt(score * (1 - score) / 100)
    a2.errorbar(i, 100 * score, yerr=100 * half, color=c, lw=2, capsize=5)
    a2.plot(i, 100 * score, "o", ms=11, color=c, mec="white", mew=2)
    a2.text(i, 100 * (score + half) + 1, f"{100 * score:.0f}%", ha="center", color=INK, fontweight="bold")
    print(run, "min %.4f at %dk" % (y.min(), x[y.argmin()]), "final %.4f" % y[-1], score)
a1.set_xlabel("training steps (thousands)")
a1.set_ylabel("held-out noise-prediction loss (final output)")
a1.set_ylim(0.025, 0.05)
a1.grid(axis="y", color=GRID, lw=.8)
a1.legend(frameon=False, loc="lower right")
a1.set_title("Held-out loss bottoms out near 9k steps, then rises (overfitting)", loc="left", color=INK, fontsize=13)
a2.set_xticks(range(3), ["4-loop\ntied", "12-block\nuntied", "6-block\nplain DiT"])
a2.set_xlim(-.6, 2.6)
a2.set_ylim(50, 100)
a2.set_ylabel("test success rate at 50k steps (%)")
a2.grid(axis="y", color=GRID, lw=.8)
a2.set_axisbelow(True)
a2.tick_params(axis="x", length=0, labelcolor=INK)
a2.set_title("Final success (100 episodes)", loc="left", color=INK, fontsize=13)
fig.suptitle("LIBERO-Long training", x=.07, ha="left", color=INK, fontsize=15, y=1.0)
fig.savefig(f"{sys.argv[2]}/long_training.png", dpi=200, bbox_inches="tight", facecolor="white")
