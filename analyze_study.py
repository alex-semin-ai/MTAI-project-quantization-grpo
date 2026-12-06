"""STEP 6 OF THE PLAN. Analysis of the sampler-quantization study and the report.
Reads the folders of the 10 runs (control, q8, q4, gauss, temp, 2 seeds), the final validations, the baseline and the noise table, and writes
  report.md                 the tables and the verdicts, with the criteria of study_criteria.json applied
  summary.json              the same numbers for other programs
  curves_stages.png         validation stages against the update, one line per mode (mean of the seeds) and thin lines per seed
  curves_entropy.png        entropy of the sampler's answers against the update (from the run logs)
  logrho_hist.png           histogram of log rho = log p_learner - log p_sampler of the sampled tokens, per mode, y axis logarithmic
  entropy_vs_gain.png       mean training entropy (x) against the gain in validation stages (y), one point per run
  per_map_diff.png          the difference to the control on each of the 15 maps, with the interval
Usage  python analyze_study.py --runs DIR [DIR ...] --out OUT [--baseline DIR] [--noise DIR] [--criteria study_criteria.json]
--runs are folders that contain the run folders (searched at any depth). A run folder is called fast_<mode>_s<seed>_..., the final validation final_fast_<mode>_s<seed>_...
(a second attempt ends with _tryN, the newest is used). Files used inside a folder
  stats.csv         tag,time,games,mean_stages,win_rate,mean_team_return,mean_steps,update,stage1_rate...   (environment)
  games.csv         tag,update,game,map_slot,map_seed,stages,won,team_return,steps   (one line per game, the fast notebook writes it)
  run.log           console log of verl-agent, lines "step:N - key:value - ..."
  logrho_hist.jsonl one line per update, histogram counts of log rho (qsampler_hook.py)
The tables are made from what exists. A missing file gives a note in the report, not a crash."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

RUN_RX = re.compile(r"^(?P<final>final_)?fast_(?P<mode>[a-z0-9_]+?)_s(?P<seed>\d+)_(?P<rest>.*?)(?:_try(?P<try>\d+))?$")
STEP_RX = re.compile(r"([\w/\.\-@]+):(-?\d+\.?\d*(?:e-?\d+)?)")
STEP_START = re.compile(r"(?:^|\s)step:(\d+) - ")
MODE_ORDER = ["control", "q8", "q8e", "q4", "q4e", "q4m", "gauss", "temp"]
MODE_BITS = {"control": 16, "q8": 8, "q8e": 8, "q4": 4, "q4e": 4, "q4m": 4}
class _Colors(dict):
    """The colors of the known modes, a new color from a palette for any other mode (a library case, a gauss or temp control of a case)."""
    PALETTE = ["#8c564b", "#bcbd22", "#7f7f7f", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#dbdb8d", "#9edae5", "#393b79", "#637939", "#8c6d31", "#843c39"]

    def __missing__(self, key):
        self[key] = self.PALETTE[len(self) % len(self.PALETTE)]
        return self[key]


COLORS = _Colors({"control": "#444444", "q8": "#1f77b4", "q8e": "#17becf", "q4": "#d62728", "q4e": "#e377c2", "q4m": "#ff7f0e", "gauss": "#2ca02c", "temp": "#9467bd"})


def mode_bits(m):
    """Bits of a mode, from the table of the first study or from quant_sampler.NAMED for a library case. Empty for a control, a schedule and anything unknown."""
    if m in MODE_BITS:
        return MODE_BITS[m]
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import quant_sampler as qs
        c = qs.NAMED.get(m)
        if c is not None:
            return c.bits if c.kind == "quant" else ""
    except ImportError:
        pass                                              # no torch here. The number is read from the name below
    if m.startswith(("gauss", "temp", "sched")) or m == "control":
        return ""
    mm = re.search(r"(?:int|fp)(\d+)", m)
    return int(mm.group(1)) if mm else ""


def is_noise_mode(m):
    """A mode that adds noise to the sampler. Not the control, not the gauss and temp controls."""
    return m != "control" and not m.startswith(("gauss", "temp"))
ENTROPY_KEY, KL_KEY, CLIP_KEY = "actor/entropy_loss", "actor/kl_loss", "actor/pg_clipfrac"


# ----------------------------------------------------------------------------------------------------------------------------------------------- reading
def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def read_log(path):
    steps = {}
    if not os.path.exists(path):
        return steps
    with open(path, errors="ignore") as f:
        for line in f:
            if "step:" not in line:
                continue
            m = STEP_START.search(line)
            if m:
                steps[int(m.group(1))] = {k: float(v) for k, v in STEP_RX.findall(line)}
    return steps


def find_runs(roots):
    """Returns {(kind, mode, seed): folder}, kind is run or final. The newest attempt (_tryN) of a name wins."""
    found = {}
    all_dirs = {}
    for root in roots:
        for d, _dirs, files in os.walk(root):
            if "stats.csv" not in files:
                continue
            m = RUN_RX.match(os.path.basename(d))
            if not m:
                continue
            key = ("final" if m.group("final") else "run", m.group("mode"), int(m.group("seed")))
            attempt = int(m.group("try") or 1)
            all_dirs.setdefault(key, []).append(d)
            if key not in found or attempt >= found[key][0]:
                found[key] = (attempt, d)
    # the same run name in two places (for example the control of seed 1 made with the vLLM seed in study_commit3 and the one made with the seed of the order in commit 12) is not decided silently
    find_runs.duplicates = [(k, [x for x in ds if x != found[k][1]], found[k][1]) for k, ds in all_dirs.items() if len(ds) > 1]
    return {k: v[1] for k, v in found.items()}


find_runs.duplicates = []


def find_baseline(roots, explicit):
    cands = [explicit] if explicit else []
    for root in roots:
        for d, _dirs, files in os.walk(root):
            if os.path.basename(d).startswith("baseline_") and "stats.csv" in files:
                cands.append(d)
    return sorted(c for c in cands if c)[-1] if cands else None


def val_curve(folder):
    """{update: mean_stages} of the validation lines of stats.csv (the last line of an update wins)."""
    out = {}
    for r in read_csv(os.path.join(folder, "stats.csv")):
        if r.get("tag") == "val":
            out[int(fnum(r.get("update"), 0))] = fnum(r.get("mean_stages"))
    return out


def per_map_stages(folder):
    """{map_seed: [stages of every game]} of the LAST validation in games.csv."""
    rows = [r for r in read_csv(os.path.join(folder, "games.csv")) if r.get("tag") == "val"]
    if not rows:
        return {}
    last = max(int(fnum(r["update"], 0)) for r in rows)
    out = {}
    for r in rows:
        if int(fnum(r["update"], 0)) == last:
            out.setdefault(r["map_seed"] if r.get("map_seed") not in (None, "") else "slot" + r["map_slot"], []).append(fnum(r["stages"]))
    return out


def group_signal(folder):
    """The learning signal of GRPO in a run. The TRAIN rows of games.csv are grouped by (update, map slot), the games of one map in one update (10 games). Returns the mean standard deviation of
    the team return inside a group and the share of groups whose games all have the same return (no spread, so no advantage and no signal from that group). {} without train rows."""
    path = os.path.join(folder, "games.csv")
    if not os.path.exists(path):
        return {}
    groups = {}
    for r in read_csv(path):
        if r.get("tag") == "train":
            groups.setdefault((r.get("update"), r.get("map_slot")), []).append(fnum(r.get("team_return")))
    sds = [float(np.std(v)) for v in groups.values() if len(v) > 1]
    if not sds:
        return {}
    return {"group_return_std": float(np.mean(sds)), "share_zero_variance_groups": float(np.mean([sd < 1e-9 for sd in sds])), "n_groups": len(sds)}


# ----------------------------------------------------------------------------------------------------------------------------------------------- statistics
def cluster_bootstrap_diff(a, b, resamples, seed, level):
    """a and b are vectors over the same maps (mean stages per map of a mode and of the control). Resamples the maps. Returns (mean diff, low, high)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(resamples, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(d.mean()), float(lo), float(hi)


def cluster_bootstrap_mean(a, resamples, seed, level):
    a = np.asarray(a, float)
    rng = np.random.default_rng(seed + 1)
    idx = rng.integers(0, len(a), size=(resamples, len(a)))
    means = a[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(a.mean()), float(lo), float(hi)


def verdict(diff, lo, hi, crit):
    if lo > 0 and diff >= crit["min_gain_stages"]:
        return "helps"
    if hi < 0 and diff <= -crit["break_loss_stages"]:
        return "breaks"
    if hi < 0:
        return "hurts_slightly"
    return "no_clear_effect"


def mean_of(xs):
    xs = [x for x in xs if x == x]
    return float(np.mean(xs)) if xs else float("nan")


# ----------------------------------------------------------------------------------------------------------------------------------------------- plots
def plots(out, curves, ent_curves, hists, scatter, permap, modes):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    made = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(out, name), dpi=130)
        made.append(name)

    if curves:
        fig = Figure(figsize=(7.5, 4.6))
        ax = fig.subplots()
        for m in modes:
            for seed, c in sorted(curves.get(m, {}).items()):
                xs = sorted(c)
                ax.plot(xs, [c[x] for x in xs], color=COLORS[m], alpha=0.25, lw=1)
            avg = mean_curve(curves.get(m, {}))
            if avg:
                ax.plot(sorted(avg), [avg[x] for x in sorted(avg)], color=COLORS[m], lw=2.2, marker="o", label=m)
        ax.set_xlabel("GRPO update (validation after this update, 0 is the start model)")
        ax.set_ylabel("Mean stages finished per game (validation, 45 games)")
        ax.set_title("Validation stages, thick line = mean of the seeds, thin = one seed (y axis does not start at 0)")
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.3)
        ax.legend()
        save(fig, "curves_stages.png")
    if ent_curves:
        fig = Figure(figsize=(7.5, 4.6))
        ax = fig.subplots()
        for m in modes:
            avg = mean_curve(ent_curves.get(m, {}))
            if avg:
                ax.plot(sorted(avg), [avg[x] for x in sorted(avg)], color=COLORS[m], lw=2, label=m)
        ax.set_xlabel("GRPO update")
        ax.set_ylabel("Entropy of the answers (nats per token)")
        ax.set_title("Entropy during training, mean of the seeds (y axis does not start at 0)")
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.3)
        ax.legend()
        save(fig, "curves_entropy.png")
    if hists:
        fig = Figure(figsize=(7.5, 4.6))
        ax = fig.subplots()
        for m in modes:
            h = hists.get(m)
            if h is None:
                continue
            counts, lo, hi, nb = h
            edges = np.linspace(lo, hi, nb + 1)
            centers = (edges[:-1] + edges[1:]) / 2
            ax.plot(centers, counts / max(1.0, counts.sum()), color=COLORS[m], label=m, lw=1.6)
        ax.set_yscale("log")
        ax.set_xlabel("log rho = log p_learner(token) - log p_sampler(token)")
        ax.set_ylabel("Share of sampled tokens per bin (logarithmic axis)")
        ax.set_title("How far the sampler is from the learner on its own samples (all updates pooled)")
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.3, which="both")
        ax.legend()
        save(fig, "logrho_hist.png")
    if scatter:
        fig = Figure(figsize=(7.0, 4.8))
        ax = fig.subplots()
        for (m, seed, x, y) in scatter:
            ax.scatter([x], [y], color=COLORS[m], s=55)
            ax.annotate(f"{m} s{seed}", (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_xlabel("Mean entropy during training (nats per token, run log actor/entropy_loss)")
        ax.set_ylabel("Gain in validation stages (final 135 games minus the start model)")
        ax.set_title("Does more exploration (entropy) give more progress? One point per run")
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.3)
        save(fig, "entropy_vs_gain.png")
    if permap:
        fig = Figure(figsize=(8.0, 4.6))
        ax = fig.subplots()
        width = 0.8 / max(1, len(permap))
        for i, (m, d) in enumerate(permap.items()):
            xs = np.arange(len(d)) + i * width
            ax.bar(xs, d, width=width, color=COLORS[m], label=m)
        ax.axhline(0, color="#444", lw=0.8)
        ax.set_xlabel("Validation map (sorted by the map seed)")
        ax.set_ylabel("Mean stages of the mode minus the control (final validation)")
        ax.set_title("Difference to the control on each of the maps")
        ax.title.set_fontsize(9)
        ax.legend()
        save(fig, "per_map_diff.png")
    return made


def mean_curve(by_seed):
    xs = sorted({x for c in by_seed.values() for x in c})
    out = {}
    for x in xs:
        v = [c[x] for c in by_seed.values() if x in c and c[x] == c[x]]
        if v:
            out[x] = float(np.mean(v))
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------------- main analysis
def analyze(runs, baseline_dir, noise_dir, criteria_path, out):
    os.makedirs(out, exist_ok=True)
    crit = json.load(open(criteria_path, encoding="utf-8"))
    crit_hash = hashlib.sha256(open(criteria_path, "rb").read()).hexdigest()
    notes = []
    modes = [m for m in MODE_ORDER if any(k[1] == m for k in runs)] + sorted({k[1] for k in runs} - set(MODE_ORDER))
    if "control" not in modes:
        notes.append("There is no control run, the differences to the control cannot be computed.")

    # pre-registration check
    stat_times = [os.path.getmtime(os.path.join(d, "stats.csv")) for (kind, _m, _s), d in runs.items() if kind == "run"]
    started = min(stat_times) if stat_times else None
    if started is not None and os.path.getmtime(criteria_path) > started + 60:
        notes.append("WARNING the criteria file is newer than the stats.csv of the first run, the criteria may have been changed after the runs started.")

    base = {"stages": float("nan")}
    if baseline_dir:
        bc = val_curve(baseline_dir)
        base["stages"] = bc.get(0, mean_of(list(bc.values())))
        rep = os.path.join(baseline_dir, "report", "baseline_report.json")
        if os.path.exists(rep):
            base["report"] = json.load(open(rep, encoding="utf-8"))
    else:
        notes.append("No baseline folder, the gain over the start model uses the validation of update 0 of each run when it exists.")

    curves, ent_curves, kl_curves, clip_curves = {}, {}, {}, {}
    run_stats = {}
    for (kind, m, seed), d in sorted(runs.items()):
        if kind != "run":
            continue
        c = val_curve(d)
        if c:
            curves.setdefault(m, {})[seed] = c
        log = read_log(os.path.join(d, "run.log"))
        ent = {s: v[ENTROPY_KEY] for s, v in log.items() if ENTROPY_KEY in v}
        if ent:
            ent_curves.setdefault(m, {})[seed] = ent
        kl_curves.setdefault(m, {})[seed] = {s: v[KL_KEY] for s, v in log.items() if KL_KEY in v}
        clip_curves.setdefault(m, {})[seed] = {s: v[CLIP_KEY] for s, v in log.items() if CLIP_KEY in v}
        extra = {k: mean_of([v[k] for v in log.values() if k in v]) for k in ("qsampler/logrho_std", "qsampler/kl_sampler_learner_k3", "qsampler/share_rho_above_C", "qsampler/n_nonfinite_tokens", "response_length/mean")}
        run_stats[(m, seed)] = {"entropy_mean": mean_of(list(ent.values())), "kl_mean": mean_of(list(kl_curves[m][seed].values())), "clipfrac_mean": mean_of(list(clip_curves[m][seed].values())),
                                "updates_logged": len(log), "val": c, **extra, **group_signal(d)}

    # final validation per map, the primary metric
    final = {}
    for (kind, m, seed), d in runs.items():
        if kind != "final":
            continue
        pm = per_map_stages(d)
        if pm:
            final.setdefault(m, {})[seed] = pm
        else:
            notes.append(f"The final validation of {m} seed {seed} has no games.csv, no per-map interval for it (stats.csv line only).")
    for key, others, used in getattr(find_runs, "duplicates", []):
        notes.append(f"WARNING the run {key[0]}:{key[1]}:s{key[2]} exists in more than one folder. Used {used}. Not used {others}. Pass one folder per commit, or check which one you want (the control of seed 1 from before commit 12 had another start policy).")
    run_keys = {(m, sd) for (k, m, sd) in runs if k == "run"}
    final_keys = {(m, sd) for (k, m, sd) in runs if k == "final"}
    for m, sd in sorted(run_keys - final_keys):
        notes.append(f"The run {m} seed {sd} has no final validation folder, it is not in the final comparison.")
    for m, sd in sorted(final_keys - run_keys):
        notes.append(f"The final validation {m} seed {sd} has no run folder, its training curves are missing.")
    maps = sorted({mp for m in final.values() for pm in m.values() for mp in pm})
    n_maps = len(maps)
    if final and n_maps != crit["plan"]["validation_maps"]:
        notes.append(f"The final validations have {n_maps} maps, the plan says {crit['plan']['validation_maps']}.")
    vec = {}
    for m, by_seed in final.items():
        rows = []
        for mp in maps:
            vals = [np.mean(pm[mp]) for pm in by_seed.values() if mp in pm]
            rows.append(float(np.mean(vals)) if vals else float("nan"))
        vec[m] = np.array(rows)
    table, permap = [], {}
    ctrl = vec.get("control")

    def matched_vectors(m):
        """The vector of the mode and the vector of the control over the seeds that both have, so a mode with seed 0 only is compared with the control of seed 0 only.
        Returns (vector of the mode, vector of the control, seeds used, note or None). Without a common seed the old comparison (all seeds of both) is used and the note says so."""
        sm, sc = set(final.get(m, {})), set(final.get("control", {}))
        common = sorted(sm & sc)
        if not common:
            return vec[m], ctrl, sorted(sm), f"{m} has seeds {sorted(sm)} and the control has seeds {sorted(sc)}, no seed in common. The difference mixes the effect of the seed with the effect of the mode."
        if len(common) == len(sm) == len(sc):
            return vec[m], ctrl, common, None
        def avg(by_seed):
            out = []
            for mp in maps:
                vals = [np.mean(by_seed[sd][mp]) for sd in common if mp in by_seed[sd]]
                out.append(float(np.mean(vals)) if vals else float("nan"))
            return np.array(out)
        return avg(final[m]), avg(final["control"]), common, f"{m} (seeds {sorted(sm)}) is compared with the control on the common seeds {common} only (the control has seeds {sorted(sc)})."
    for m in modes:
        row = {"mode": m, "bits": mode_bits(m), "seeds_final": sorted(final.get(m, {})), "final_stages": None, "ci_low": None, "ci_high": None,
               "diff": None, "diff_low": None, "diff_high": None, "verdict": "no final validation"}
        if m in vec and np.isnan(vec[m]).any():
            notes.append(f"WARNING {m} has no games on {int(np.isnan(vec[m]).sum())} of the {n_maps} validation maps (an interrupted or damaged final validation). It gets no verdict.")
        if m in vec and not np.isnan(vec[m]).any():
            mean, lo, hi = cluster_bootstrap_mean(vec[m], crit["bootstrap_resamples"], crit["bootstrap_seed"], crit["ci_level"])
            row.update(final_stages=mean, ci_low=lo, ci_high=hi)
            if m != "control" and ctrl is not None and not np.isnan(ctrl).any():
                vm, vc, used_seeds, seed_note = matched_vectors(m)
                if seed_note:
                    notes.append(seed_note)
                row["diff_seeds"] = used_seeds
                dm, dlo, dhi = cluster_bootstrap_diff(vm, vc, crit["bootstrap_resamples"], crit["bootstrap_seed"], crit["ci_level"])
                row.update(diff=dm, diff_low=dlo, diff_high=dhi, verdict=verdict(dm, dlo, dhi, crit))
                permap[m] = vm - vc
            elif m == "control":
                row["verdict"] = "reference"
        # entropy against the control
        ents = [s["entropy_mean"] for (mm, _sd), s in run_stats.items() if mm == m]
        row["entropy_mean"] = mean_of(ents)
        table.append(row)
    ent_ctrl = next((r["entropy_mean"] for r in table if r["mode"] == "control"), float("nan"))
    for r in table:
        rel = (r["entropy_mean"] - ent_ctrl) / abs(ent_ctrl) if ent_ctrl == ent_ctrl and ent_ctrl else float("nan")
        r["entropy_rel_to_control"] = rel
        r["explores_more"] = bool(rel == rel and rel >= crit["entropy_increase_rel"] and r["mode"] != "control")

    # mean stages of the 45-game validations (every 5 updates), per mode
    val_points = {m: mean_curve(curves.get(m, {})) for m in modes}

    # log rho histograms (all updates pooled), per mode
    hists = {}
    for (kind, m, seed), d in runs.items():
        if kind != "run":
            continue
        for r in [json.loads(x) for x in open(os.path.join(d, "logrho_hist.jsonl"))] if os.path.exists(os.path.join(d, "logrho_hist.jsonl")) else []:
            counts = np.array(r["counts"], float)
            lo, hi, nb = r["edges"]
            if m in hists:
                hists[m] = (hists[m][0] + counts, lo, hi, nb)
            else:
                hists[m] = (counts, lo, hi, nb)

    # entropy against the gain
    scatter = []
    for (kind, m, seed), d in sorted(runs.items()):
        if kind != "final":
            continue
        fm = per_map_stages(d)
        stages = mean_of([x for v in fm.values() for x in v]) if fm else mean_of([fnum(r.get("mean_stages")) for r in read_csv(os.path.join(d, "stats.csv")) if r.get("tag") == "val"][-1:])
        rs = run_stats.get((m, seed))
        start = base["stages"] if base["stages"] == base["stages"] else (rs["val"].get(0, float("nan")) if rs else float("nan"))
        if rs and stages == stages and start == start and rs["entropy_mean"] == rs["entropy_mean"]:
            scatter.append((m, seed, rs["entropy_mean"], stages - start))

    made = plots(out, curves, ent_curves, hists, scatter, permap, modes)

    # bits question
    helps = [r for r in table if r["verdict"] == "helps" and is_noise_mode(r["mode"])]
    breaks = [r for r in table if r["verdict"] in ("breaks", "hurts_slightly") and is_noise_mode(r["mode"])]
    gv = {r["mode"]: r["verdict"] for r in table}
    answer = []
    answer.append("Noise helps exploration at: " + (", ".join((f"{r['mode']} ({r['bits']} bits)" if r["bits"] != "" else r["mode"]) for r in sorted(helps, key=lambda r: (r["bits"] == "", r["bits"] or 0))) if helps else "no quantization config (no verdict is helps)"))
    answer.append("The noise hurts or breaks the game at: " + (", ".join((f"{r['mode']} ({r['bits']} bits, {r['verdict']})" if r["bits"] != "" else f"{r['mode']} ({r['verdict']})") for r in sorted(breaks, key=lambda r: (r["bits"] == "", r["bits"] or 0))) if breaks else "no config"))
    if "q4" in gv and "gauss" in gv:
        answer.append(f"Control, Gaussian weight noise of the same strength as q4 has the verdict {gv['gauss']}, q4 has {gv['q4']}. " +
                      ("The effect is the same, it is the noise and not the quantization grid." if gv["gauss"] == gv["q4"] else "The verdicts differ, so the structure of the quantization noise matters."))
    if "q4" in gv and "temp" in gv:
        answer.append(f"Control, higher temperature with the same entropy has the verdict {gv['temp']}, q4 has {gv['q4']}. " +
                      ("Temperature explains as much as the quantization." if gv["temp"] == gv["q4"] else "The temperature control behaves differently from q4."))

    for m in modes:                                              # the controls of every noise mode that has them (gauss_<mode> and temp_<mode>)
        if is_noise_mode(m):
            for ctl, label in (("gauss_" + m, "Gaussian weight noise of the same strength"), ("temp_" + m, "higher temperature with the same entropy")):
                if ctl in gv and m in gv:
                    answer.append(f"Control, {label} ({ctl}), has the verdict {gv[ctl]}. {m} has {gv[m]}.")

    # noise table of step 3, for the report
    noise_rows = read_csv(os.path.join(noise_dir, "noise_table.csv")) if noise_dir else []

    summary = {"criteria_sha256": crit_hash, "criteria_file": os.path.abspath(criteria_path), "baseline_stages": base["stages"], "table": table, "val_points": {m: {str(k): v for k, v in c.items()} for m, c in val_points.items()},
               "run_stats": {f"{m}_s{s}": {k: (v if k != "val" else {str(a): b for a, b in v.items()}) for k, v in d.items()} for (m, s), d in run_stats.items()},
               "maps": maps, "plots": made, "notes": notes, "answer": answer}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1, default=float)
    write_report(out, summary, crit, table, run_stats, val_points, noise_rows, made)
    return summary


def f3(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def write_report(out, summary, crit, table, run_stats, val_points, noise_rows, made):
    L = []
    L.append("# Sampler quantization as exploration noise, results of the GRPO runs\n")
    L.append(f"Written by analyze_study.py on {time.strftime('%Y-%m-%d %H:%M')}. Criteria file {os.path.basename(summary['criteria_file'])}, sha256 `{summary['criteria_sha256'][:16]}...` (fixed before the runs).\n")
    for n in summary["notes"]:
        L.append(f"- NOTE {n}")
    L.append("\n## Answer in short\n")
    for a in summary["answer"]:
        L.append(f"- {a}")
    L.append("\n## Primary metric, final validation (135 games, exact weights)\n")
    L.append(f"Start model, stages: {f3(summary['baseline_stages'])}. Intervals are {int(crit['ci_level'] * 100)} percent, {crit['ci_method']}.\n")
    L.append("| mode | bits | seeds | final stages | interval | difference to control | interval of the difference | verdict | mean entropy | entropy vs control |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in table:
        L.append(f"| {r['mode']} | {r['bits']} | {','.join(map(str, r['seeds_final']))} | {f3(r['final_stages'])} | [{f3(r['ci_low'])}, {f3(r['ci_high'])}] | {f3(r['diff'])} | [{f3(r['diff_low'])}, {f3(r['diff_high'])}] | "
                 f"{r['verdict']}{' (explores more)' if r['explores_more'] else ''} | {f3(r['entropy_mean'], 4)} | {f3(r['entropy_rel_to_control'] * 100 if r['entropy_rel_to_control'] == r['entropy_rel_to_control'] else float('nan'), 1)} % |")
    L.append("\nRules of the verdict (fixed in advance)\n")
    for k, v in crit["rules"].items():
        L.append(f"- {k}. {v}")
    L.append("\n## Validation every 5 updates (45 games, mean of the seeds)\n")
    ups = sorted({u for c in val_points.values() for u in c})
    L.append("| mode | " + " | ".join(f"update {u}" for u in ups) + " |")
    L.append("|---|" + "---|" * len(ups))
    for m, c in val_points.items():
        L.append(f"| {m} | " + " | ".join(f3(c.get(u), 2) for u in ups) + " |")
    L.append("\n## Training diagnostics (mean over the updates and seeds)\n")
    L.append("| run | entropy | KL to the start model | share of clipped tokens | log rho std | KL(sampler to learner) k3 | share of rho above C | tokens with non finite log-prob | answer length | return spread in a group | share of groups without spread |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for (m, s), d in sorted(run_stats.items()):
        L.append(f"| {m} s{s} | {f3(d['entropy_mean'], 4)} | {f3(d['kl_mean'], 5)} | {f3(d['clipfrac_mean'], 4)} | {f3(d.get('qsampler/logrho_std'), 4)} | {f3(d.get('qsampler/kl_sampler_learner_k3'), 5)} | "
                 f"{f3(d.get('qsampler/share_rho_above_C'), 4)} | {f3(d.get('qsampler/n_nonfinite_tokens'), 1)} | {f3(d.get('response_length/mean'), 1)} | {f3(d.get('group_return_std'), 3)} | {f3(d.get('share_zero_variance_groups'), 3)} |")
    if noise_rows:
        L.append("\n## Noise without training (step 3), for reference\n")
        keys = [k for k in ("config", "variant", "T", "logrho_std", "kl_clean_sampler", "ent_diff", "argmax_changed", "action_argmax_agree") if k in noise_rows[0]]
        L.append("| " + " | ".join(keys) + " |")
        L.append("|" + "---|" * len(keys))
        for r in noise_rows:
            L.append("| " + " | ".join(r.get(k, "") for k in keys) + " |")
    L.append("\n## Figures\n")
    for p in made:
        L.append(f"- `{p}`")
    L.append("\n## What the numbers cannot say\n")
    L.append("- One or two seeds per mode (the column `seeds` and `diff_seeds` in `summary.json` say which). The interval covers the choice of the 15 maps, not the randomness of training between seeds. The difference to the control uses only the seeds that the mode and the control both have. The seed to seed range is in `summary.json` (`run_stats`).")
    n_tests = sum(1 for r in table if r["verdict"] not in ("reference", "no final validation"))
    L.append(f"- Many comparisons. This report has {n_tests} verdicts, each with its own {int(round(crit['ci_level'] * 100))} percent interval and no correction for the number of tests. With that many, one false 'helps' is not unlikely. A mode counts as a finding only if it also holds on a second seed or a repeat, and the controls (Gaussian noise, temperature) say what the gain is due to. The verdicts of a control and of its case are each taken against the plain control, they are not a test of the case against its control. Equal labels do not prove equal effects.")
    L.append("- 20 updates is short. A verdict of no_clear_effect means the study had no power for the size of effect in the criteria, not that there is no effect.")
    L.append("- The noise measured in step 3 uses forced answers of the archive. Under GRPO the sampler produces its own answers.")
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--noise", default=None)
    ap.add_argument("--criteria", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "study_criteria.json"))
    a = ap.parse_args(argv)
    runs = find_runs(a.runs)
    if not runs:
        print("FAILED no run folders (fast_<mode>_s<seed>_... with a stats.csv) under", a.runs)
        return 1
    print(f"found {sum(1 for k in runs if k[0] == 'run')} runs and {sum(1 for k in runs if k[0] == 'final')} final validations:", sorted(f"{k[0]}:{k[1]}:s{k[2]}" for k in runs))
    s = analyze(runs, find_baseline(a.runs, a.baseline), a.noise, a.criteria, a.out)
    print("wrote", os.path.join(a.out, "report.md"), "and", len(s["plots"]), "figures")
    for line in s["answer"]:
        print(" -", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
