"""§5.11 archive figure: host contrast path decomposition and B/R transport shares."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"D:/projPaperNew"
NEW = ROOT + "/results/head_partition_511"
dec = json.load(open(NEW + "/decisions511.json", encoding="utf-8"))
an = json.load(open(NEW + "/analysis511.json", encoding="utf-8"))

fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), facecolor="white")
ax = axes[0]
keys = ["B", "R", "E", "C"]
means, los, his = [], [], []
for k in keys:
    s = dec["rule1"]["H"][k]
    means.append(s["mean"])
    los.append(s["mean"] - s["ci"][0])
    his.append(s["ci"][1] - s["mean"])
y = np.arange(len(keys))[::-1]
ax.barh(y, means, color=["#8FB3D9", "#1167A6", "#122943", "#C9D6E3"], height=0.58)
ax.errorbar(means, y, xerr=[los, his], fmt="none", ecolor="#334455", capsize=4, lw=1.4)
ax.axvline(0, color="#666666", lw=1)
ax.set_yticks(y, [f"H({k})" for k in keys])
ax.set_xlabel("NeRF host minus GS host PSNR (dB), 95% CI")
ax.set_title("Host difference path decomposition", loc="left", fontsize=12, weight="bold")
for yy, m in zip(y, means):
    ax.text(m + (0.08 if m >= 0 else -0.08), yy + 0.24, f"{m:+.2f}",
            ha="left" if m >= 0 else "right", fontsize=10)
ax.set_xlim(-0.6, 4.4)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#E3E8EE", lw=0.8)
ax.set_axisbelow(True)

ax = axes[1]
labels = ["GS\nrow equal-frame", "GS\nrow pooled", "NeRF\nrow equal-frame", "NeRF\nrow pooled"]
bvals, rvals = [], []
for h in ("gs", "nerf"):
    p = an["paths"][h]["paths"]
    B = np.array(p["B"]["absY"]["values"])
    R = np.array(p["R"]["absY"]["values"])
    bvals += [float(np.mean(B / (B + R))), float(B.sum() / (B.sum() + R.sum()))]
    rvals += [1 - bvals[-2], 1 - bvals[-1]]
x = np.arange(len(labels))
ax.bar(x, np.array(bvals) * 100, color="#BE4B19", width=0.58,
       label="B (blocked near path)")
ax.bar(x, np.array(rvals) * 100, bottom=np.array(bvals) * 100,
       color="#1167A6", width=0.58, label="R (remaining object path)")
for i, v in enumerate(bvals):
    ax.text(i, v * 50, f"{v*100:.1f}%", ha="center", va="center", color="white", fontsize=10)
ax.set_xticks(x, labels, fontsize=9)
ax.set_ylim(0, 100)
ax.set_ylabel("Share of Σ|Y(T_pre ⊙ (N−J))| (%)")
ax.set_title("Object-side B / R transport difference", loc="left", fontsize=12, weight="bold")
ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.18))
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = NEW + "/fig511.png"
fig.savefig(out, dpi=160, bbox_inches="tight")
print("wrote", out)
