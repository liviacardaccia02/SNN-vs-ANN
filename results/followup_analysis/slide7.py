import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Means of 3 seeds, results/followup_analysis/tables.md
T = [1, 3, 6, 12]
arms = [("Direct SG (lr 1e-3)", "#2f75d6", [97.62, 98.40, 98.88, 99.03]),
        ("Hybrid, lr 1e-3", "#16a38c", [96.85, 98.34, 98.66, 98.77]),
        ("Hybrid, lr 1e-4", "#e8673a", [96.10, 97.59, 98.06, 98.20])]
assert all(len(v) == len(T) for _, _, v in arms)

plt.rcParams.update({"font.family": "sans-serif", "font.size": 14})
fig, ax = plt.subplots(figsize=(8, 5.6), dpi=300)
for lab, c, v in arms:
    ax.plot(T, v, color=c, lw=3, marker="o", ms=9, label=lab)
ax.set_xscale("log")
ax.set_xticks(T, [str(t) for t in T])
ax.minorticks_off()
ax.set_xlim(0.8, 15)
ax.set_ylim(96.0, 99.5)
ax.set_xlabel("time-steps T (train = test)")
ax.set_ylabel("test accuracy (%)")
ax.set_title("Test accuracy (%), up to 60 epochs, mean of 3 seeds", fontsize=14, color="#444")
ax.grid(axis="y", color="#ccc", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=12)
fig.tight_layout()
fig.savefig("slide7_accuracy_vs_T.png", bbox_inches="tight", facecolor="white")
