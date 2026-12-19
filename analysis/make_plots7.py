"""p15, commit 13 results. Left, the final stage of the baseline and of the three commit 13 runs with the 95 percent interval over maps. Right, the rise of the entropy of the answers in training against the baseline. Data in c13_data.json (an13.py) and slide_data.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Calibri", "font.size": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 14, "axes.edgecolor": "#8C939C", "savefig.dpi": 200})
d13 = json.load(open(HERE / "c13_data.json"))
sd = json.load(open(HERE / "slide_data.json"))
rows = [("control", "Бейзлайн", "#494949", sd["final_control_s0"], 0.0),
        ("int3_g32", "INT3\nпо группам\nвесов", "#2F80ED", d13["int3_g32"]["mean"], d13["int3_g32"]["entropy_rel"]),
        ("gauss_int3_g32", "Гауссов шум\nкак INT3\nпо группам", "#A24FD6", d13["gauss_int3_g32"]["mean"], d13["gauss_int3_g32"]["entropy_rel"]),
        ("temp_int3_emb", "Температура\nкак INT3\nна эмбеддинге", "#D1A683", d13["temp_int3_emb"]["mean"], d13["temp_int3_emb"]["entropy_rel"])]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
for i, (k, lab, col, (m, lo, hi), er) in enumerate(rows):
    a1.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col, capsize=7, ms=13, lw=2.5, zorder=3)
    a1.text(i, hi + 0.06, f"{m:.2f}", ha="center", fontsize=15, fontweight="bold", color="#151A26")
a1.axhline(rows[0][3][0], color="#494949", ls="--", lw=1.4, zorder=1)
a1.text(3.45, rows[0][3][0] + 0.03, "бейзлайн", ha="right", va="bottom", fontsize=12, color="#494949")
a1.set_xticks(range(4))
a1.set_xticklabels([r[1] for r in rows], fontsize=11)
a1.set_xlim(-0.5, 3.5)
a1.set_ylim(2.4, 4.0)
a1.set_xlabel("Режим сэмплера")
a1.set_ylabel("Средний достигнутый этап\n(135 траекторий, 15 карт, интервал 95 процентов)")
a1.grid(axis="y", color="#E8ECEE")
vals = [100 * r[4] for r in rows]
a2.bar(range(4), vals, color=[r[2] for r in rows], width=0.62, zorder=3)
for i, v in enumerate(vals):
    a2.text(i, v + 0.4, f"{v:+.1f}" if i else "0", ha="center", fontsize=14, fontweight="bold", color="#151A26")
a2.set_xticks(range(4))
a2.set_xticklabels([r[1] for r in rows], fontsize=11)
a2.set_xlabel("Режим сэмплера")
a2.set_ylabel("Рост энтропии ответов в обучении\nотносительно бейзлайна, проценты")
a2.set_ylim(0, 19)
a2.grid(axis="y", color="#E8ECEE")
fig.tight_layout()
fig.savefig(HERE / "plots" / "p15_commit13.png", facecolor="white", bbox_inches="tight", pad_inches=0.12)
print([(r[0], round(r[3][0], 3), round(100 * r[4], 1)) for r in rows])
