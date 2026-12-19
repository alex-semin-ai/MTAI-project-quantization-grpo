"""p14, success rate (SR) of every link of the chain and the Crafter style score, from the per-link rates of the final validation (stats.csv, via explore_data.json)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Calibri", "font.size": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 14, "axes.edgecolor": "#8C939C", "savefig.dpi": 200})
ed = json.load(open(HERE / "explore_data.json"))
MODES = ["control", "q8", "q4", "gauss", "ao_int2_g32_attn", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn"]
NAMES = ["Бейзлайн", "INT8", "INT4", "Гауссов шум\nкак INT4", "INT2\nна внимании", "Гауссов шум\nкак INT2", "Температура"]
COLOR = {"control": "#494949", "q8": "#7FD6CB", "q4": "#11C1AC", "gauss": "#614FCE", "ao_int2_g32_attn": "#005960", "gauss_ao_int2_g32_attn": "#D64F9B", "temp_ao_int2_g32_attn": "#D1A683"}
sr = np.array([[100 * v for v in ed[m]["link"]] for m in MODES])          # modes x 9 links, percent of the 135 games that completed the link
score = np.exp(np.mean(np.log(1 + sr), axis=1)) - 1                        # the Crafter score, a geometric mean of (1 + SR) over the links, SR in percent
for m, s in zip(MODES, score):
    print(m, round(float(s), 2))
json.dump({m: float(s) for m, s in zip(MODES, score)}, open(HERE / "sr_score.json", "w"), indent=1)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
im = a1.imshow(sr, cmap="GnBu", aspect="auto", vmin=0, vmax=100)
for i in range(sr.shape[0]):
    for j in range(sr.shape[1]):
        v = sr[i, j]
        a1.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=11, color="white" if v > 55 else "#151A26")
a1.set_xticks(range(9))
a1.set_xticklabels(range(1, 10))
a1.set_yticks(range(len(MODES)))
a1.set_yticklabels(NAMES, fontsize=12)
a1.set_xlabel("Звено цепочки (этап)")
a1.set_ylabel("Режим сэмплера")
for s in ("left", "bottom"):
    a1.spines[s].set_visible(False)
a1.tick_params(length=0)
cb = fig.colorbar(im, ax=a1, fraction=0.035, pad=0.02)
cb.set_label("Успех, % траекторий")
x = np.arange(len(MODES))
a2.bar(x, score, color=[COLOR[m] for m in MODES], width=0.7)
for i, s in enumerate(score):
    a2.text(i, s + 0.15, f"{s:.2f}", ha="center", fontsize=12, fontweight="bold", color="#151A26")
a2.set_xticks(x)
a2.set_xticklabels(NAMES, fontsize=10, rotation=35, ha="right")
a2.set_xlabel("Режим сэмплера")
a2.set_ylabel("Оценка по звеньям (среднее геометрическое)")
a2.set_ylim(0, max(score) * 1.15)
fig.tight_layout()
fig.savefig(HERE / "plots" / "p14_success_rate.png", facecolor="white", bbox_inches="tight", pad_inches=0.12)
