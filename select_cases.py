"""Picks the cases for the GRPO runs from the noise table of a sweep (run_lib_sweep.py). The rule is fixed here, BEFORE any GRPO outcome of the library cases exists.

Rule (all numbers come from the sweep, measured without training on the archive of the start model)
  weak       the mean entropy of the sampler is less than ENT_MIN (5 percent) above the clean model. Not worth a training run, the sampler hardly differs from the clean model.
  candidate  entropy at least 5 percent above the clean model AND argmax changed on at most ARGMAX_MAX (15 percent) of the tokens AND the action argmax agrees on at least 85 percent.
  strong     entropy at least 5 percent above AND argmax changed on more than 15 percent of the tokens, or the action argmax agreement is below 85 percent. The sampler is a different policy.
Choice. From the candidates, ordered by the spread of the log-ratio (logrho_std), the weakest, the middle one and the strongest are picked (at most 3, fewer when there are fewer).
Their matched controls are run too (gauss_<case>, and temp_<case> with the matched temperature from the same sweep).
The numbers of the rule are arguments, so a different rule can be tried, but the default is the rule above and every table lists every case, none is hidden.

Usage  python select_cases.py SWEEP_DIR [SWEEP_DIR ...] [--out DIR] [--ent-min 0.05] [--argmax-max 0.15] [--agree-min 0.85]
Several sweeps can be combined (a case measured in a later folder replaces the same case of an earlier one). Writes selection.md, selection.json (with the matched temperatures) and
dose_response.png into --out (default the first sweep folder). New files, nothing is overwritten."""
import argparse
import csv
import json
import math
import os
import sys


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def classify(row, ent_min, argmax_max, agree_min):
    ent_rel = num(row["ent_diff"]) / num(row["ent_clean"]) if num(row["ent_clean"]) else float("nan")
    chg, agree = num(row["argmax_changed"]), num(row["action_argmax_agree"])
    if ent_rel != ent_rel or chg != chg or agree != agree:          # a missing number (for example no action tokens) is not turned into a class
        return "unknown", ent_rel
    if ent_rel < ent_min:
        return "weak", ent_rel
    if chg <= argmax_max and agree >= agree_min:
        return "candidate", ent_rel
    return "strong", ent_rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dirs", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ent-min", type=float, default=0.05)
    ap.add_argument("--argmax-max", type=float, default=0.15)
    ap.add_argument("--agree-min", type=float, default=0.85)
    ap.add_argument("--max-pick", type=int, default=3)
    a = ap.parse_args()
    out_dir = a.out or a.sweep_dirs[0]
    os.makedirs(out_dir, exist_ok=True)
    outs = [os.path.join(out_dir, n) for n in ("selection.md", "selection.json", "dose_response.png")]
    if any(os.path.exists(o) for o in outs):                        # checked before anything is written, so no partial state is left
        raise SystemExit("one of selection.md, selection.json, dose_response.png exists in " + out_dir + ". Nothing is overwritten. Move them yourself or copy the sweep folder.")
    rows, temps, temps_action, temp_ok, source = [], {}, {}, {}, {}
    for d in a.sweep_dirs:                                          # a later folder replaces the same case of an earlier one
        folder_rows = read_rows(os.path.join(d, "noise_table.csv"))
        for r in folder_rows:                                       # the temperature of a case must come from the folder of its quant row
            if r["variant"] == "quant":
                rows = [x for x in rows if x["config"] != r["config"]] + [r]
                source[r["config"]] = d
                for dct in (temps, temps_action, temp_ok):
                    dct.pop(r["config"], None)
        for r in folder_rows:
            if r["variant"] == "temp":
                temps[r["config"]] = num(r["T"])
                temps_action[r["config"]] = num(r.get("action_ent_diff"))    # the temperature is matched on ALL tokens, the action entropy of that control is shown too
                temp_ok[r["config"]] = not r.get("temp_note")
    table = []
    for r in rows:
        cls, ent_rel = classify(r, a.ent_min, a.argmax_max, a.agree_min)
        table.append({"case": r["config"], "class": cls, "ent_rel": ent_rel, "logrho_std": num(r["logrho_std"]), "kl": num(r["kl_clean_sampler"]), "argmax_changed": num(r["argmax_changed"]),
                      "action_agree": num(r["action_argmax_agree"]), "action_ent_diff": num(r.get("action_ent_diff")), "action_ent_clean": num(r.get("action_ent_clean")),
                      "action_nongreedy_clean": num(r.get("action_nongreedy_clean")), "action_nongreedy_sampler": num(r.get("action_nongreedy_sampler")), "matched_T": temps.get(r["config"], float("nan")),
                      "temp_action_ent_diff": temps_action.get(r["config"], float("nan")), "source": source.get(r["config"], "")})
    cand = sorted((t for t in table if t["class"] == "candidate"), key=lambda t: t["logrho_std"])
    picks = []
    if cand:
        idx = sorted({0, len(cand) // 2, len(cand) - 1})
        picks = [cand[i] for i in idx][: a.max_pick]
    table.sort(key=lambda t: t["logrho_std"])

    def f(v, p=4):
        return "" if v != v else f"{v:.{p}f}"

    md = [f"# Selection of cases from {', '.join(a.sweep_dirs)}", "",
          f"Rule fixed before any GRPO outcome. weak = entropy less than {a.ent_min:.0%} above the clean model. candidate = at least {a.ent_min:.0%} above, argmax changed on at most {a.argmax_max:.0%} of the tokens, "
          f"action argmax agreement at least {a.agree_min:.0%}. strong = at least {a.ent_min:.0%} above but beyond the argmax limits. Picks = the weakest, the middle and the strongest candidate by log-ratio spread.", "",
          "| case | class | entropy rise | log-ratio std | KL(clean to sampler) | argmax changed | action argmax agree | action entropy diff | non-greedy mass clean | non-greedy mass sampler | matched T | action entropy diff of the temp control |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        mark = " **picked**" if t in picks else ""
        cls = t["class"] + (f" (argmax changes on {t['argmax_changed']:.0%})" if t["class"] == "weak" and t["argmax_changed"] == t["argmax_changed"] and t["argmax_changed"] > a.argmax_max else "")
        md.append(f"| {t['case']}{mark} | {cls} | {t['ent_rel']:.1%} | {f(t['logrho_std'])} | {f(t['kl'], 5)} | {t['argmax_changed']:.1%} | {t['action_agree']:.1%} | {f(t['action_ent_diff'], 4)} | "
                  f"{f(t['action_nongreedy_clean'])} | {f(t['action_nongreedy_sampler'])} | {f(t['matched_T'], 4)} | {f(t['temp_action_ent_diff'], 4)} |")
    md += ["", f"Picked cases ({len(picks)}). " + (", ".join(t["case"] for t in picks) if picks else "none, no case is a candidate under this rule."),
           "The number of cases by class: " + ", ".join(f"{c} {sum(1 for t in table if t['class'] == c)}" for c in ("weak", "candidate", "strong"))]
    with open(os.path.join(out_dir, "selection.md"), "x", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, "selection.json"), "x", encoding="utf-8") as fh:
        json.dump({"rule": {"ent_min": a.ent_min, "argmax_max": a.argmax_max, "agree_min": a.agree_min, "max_pick": a.max_pick}, "table": table, "picked": [t["case"] for t in picks], "sources": list(a.sweep_dirs),
                   "matched_T": {c: round(T, 5) for c, T in temps.items() if temp_ok.get(c) and T == T and 0.5 < T < 4.0}},
                  fh, indent=1, default=lambda v: None if (isinstance(v, float) and math.isnan(v)) else v)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"weak": "#7f7f7f", "candidate": "#2ca02c", "strong": "#d62728", "unknown": "#000000"}
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
        ax = axes[0]
        for t in table:
            ax.scatter(t["logrho_std"], 100 * t["ent_rel"], c=colors[t["class"]], s=46, edgecolors="black" if t in picks else "none", linewidths=1.6)
            if t["class"] != "weak" or t["logrho_std"] > 0.05:
                ax.annotate(t["case"], (t["logrho_std"], 100 * t["ent_rel"]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        ax.axhline(100 * a.ent_min, color="black", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("spread of log(p_sampler / p_clean) of the sampled token (std, log axis)")
        ax.set_ylabel("rise of the mean token entropy over the clean model (percent)")
        ax.set_title("Dose and response of each sampler case (dashed line = 5 percent)")
        ax = axes[1]
        for t in table:
            ax.scatter(100 * t["ent_rel"], 100 * t["argmax_changed"], c=colors[t["class"]], s=46, edgecolors="black" if t in picks else "none", linewidths=1.6)
        ax.axhline(100 * a.argmax_max, color="black", lw=0.8, ls="--")
        ax.axvline(100 * a.ent_min, color="black", lw=0.8, ls="--")
        ax.set_xlabel("rise of the mean token entropy (percent)")
        ax.set_ylabel("tokens whose most likely token changes (percent)")
        ax.set_title("What the entropy costs. green = candidate, grey = weak, red = strong, black ring = picked")
        fig.tight_layout()
        with open(os.path.join(out_dir, "dose_response.png"), "xb") as fh_png:
            fig.savefig(fh_png, dpi=130, format="png")
        plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    print("\n".join(md[:6]))
    print("picked:", [t["case"] for t in picks])


if __name__ == "__main__":
    main()
