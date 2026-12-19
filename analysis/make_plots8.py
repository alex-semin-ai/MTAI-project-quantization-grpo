"""New. p16_commit14.png, differences from the baseline of the same seed (seed 0, seed 1, both seeds pooled) for three modes, and quantization minus Gaussian noise on the embedding."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
EXP = r"<home>\Desktop\proposals\experiment_results"
sys.path.insert(0, EXP + r"\grpo_fast")
import analyze_study as an
crit = json.load(open(EXP + r"\grpo_fast\study_criteria.json"))
BR, BS, CL = crit["bootstrap_resamples"], crit["bootstrap_seed"], crit["ci_level"]
plt.rcParams.update({"font.family": "Calibri", "font.size": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 14, "axes.edgecolor": "#8C939C", "savefig.dpi": 200})
d = json.load(open(HERE / "c14_data.json"))
modes = [("ao_int3_pc_emb", "INT3\nна эмбеддинге", "#005960"), ("gauss_ao_int3_pc_emb", "Гауссов шум\nкак INT3\nна эмбеддинге", "#D64F9B"), ("ao_int3_g32", "INT3\nпо группам\nвесов", "#2F80ED")]
V = lambda m, s: np.array(d[m][s]["vec"])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.5, 1]})
MK = {"0": ("o", "сид 0"), "1": ("s", "сид 1"), "pooled": ("D", "оба сида вместе")}
def pt(ax, x, r, col, mk, ms, fill=True):
    ax.errorbar(x, r[0], yerr=[[r[0] - r[1]], [r[2] - r[0]]], fmt=mk, color=col, ecolor=col, capsize=5, ms=ms, lw=2, zorder=3, mfc=col if fill else "white")
    ax.text(x + (0.36 if mk == "D" else 0.24), r[0], f"{r[0]:+.2f}", va="center", fontsize=11, color="#151A26")
for i, (m, lab, col) in enumerate(modes):
    for j, k in enumerate(("0", "1", "pooled")):
        r = d[m][k]["diff"] if k != "pooled" else d[m]["pooled"]
        pt(a1, i * 4 + j, r, col, MK[k][0], 10 if k != "pooled" else 11, fill=(k == "pooled"))
a1.axhline(0, color="#494949", ls=(0, (5, 3)), lw=1.4, zorder=1)
a1.set_xticks([i * 4 + 1 for i in range(3)]); a1.set_xticklabels([m[1] for m in modes], fontsize=12)
a1.set_xlim(-0.8, 11.3); a1.set_ylim(-0.9, 0.6)
a1.set_xlabel("Режим сэмплера")
a1.set_ylabel("Разница с бейзлайном того же сида\n(этап, интервал 95 процентов)")
a1.grid(axis="y", color="#E8ECEE"); a1.set_axisbelow(True)
a1.legend(handles=[Line2D([], [], marker=MK[k][0], color="#494949", ls="", mfc="#494949" if k == "pooled" else "white", ms=9, label=MK[k][1]) for k in ("0", "1", "pooled")], loc="upper center", ncol=3, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 1.0))
rows = []
for k in ("0", "1", "pooled"):
    q, g = (V("ao_int3_pc_emb", "0"), V("gauss_ao_int3_pc_emb", "0")) if k == "0" else (V("ao_int3_pc_emb", "1"), V("gauss_ao_int3_pc_emb", "1")) if k == "1" else ((V("ao_int3_pc_emb", "0") + V("ao_int3_pc_emb", "1")) / 2, (V("gauss_ao_int3_pc_emb", "0") + V("gauss_ao_int3_pc_emb", "1")) / 2)
    rows.append(an.cluster_bootstrap_diff(q, g, BR, BS, CL))
for j, (k, r) in enumerate(zip(("0", "1", "pooled"), rows)):
    pt(a2, j, r, "#005960", MK[k][0], 10 if k != "pooled" else 11, fill=(k == "pooled"))
a2.axhline(0, color="#494949", ls=(0, (5, 3)), lw=1.4, zorder=1)
a2.set_xticks(range(3)); a2.set_xticklabels([MK[k][1].replace("оба сида вместе", "оба сида\nвместе") for k in ("0", "1", "pooled")], fontsize=12)
a2.set_xlim(-0.5, 2.8); a2.set_ylim(-0.3, 1.0)
a2.set_xlabel("Сид")
a2.set_ylabel("INT3 на эмбеддинге минус гауссов шум\n(этап, интервал 95 процентов)")
a2.grid(axis="y", color="#E8ECEE"); a2.set_axisbelow(True)
fig.tight_layout()
fig.savefig(HERE / "plots" / "p16_commit14.png", facecolor="white", bbox_inches="tight", pad_inches=0.12)
print([[round(float(x), 3) for x in r] for r in rows])
