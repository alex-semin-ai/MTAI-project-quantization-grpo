"""Exploration measures per update of every run, from files the runs already write. No rerun, no GPU.
Usage  python explore_metrics.py --runs FOLDER [FOLDER ...] [--out OUT_DIR]
FOLDER is any folder that holds run folders (the same as analyze_study.py). Writes OUT_DIR/explore_metrics.csv (one line per run, tag and update) and OUT_DIR/explore_report.md.

Where the numbers come from
  games.csv         one line per game (tag train or val, update, game, map_slot, map_seed, stages, won, team_return, steps). Only the runs of the commits 11 and later have the TRAINING
                    lines. A group is the games of one map in one rollout (10 games of one map in training, 9 in validation).
  explore_games.csv one line per game with the executed actions, written by the runs of the commits after the explore patch (explore_manager.py). Optional.
  run.log           the metrics of the hook (explore/*, written by qsampler_hook.py in the runs after the explore patch). Optional.

Measures (every one is a column of explore_metrics.csv)
  stage1_rate .. stage9_rate   share of the games that reached each stage of the chain. The deep stages (iron, furnace, diamond) are the ones that need exploration.
  best_in_group, mean_in_group, best_gap   mean over the groups of the best stage of the group, of the mean stage of the group, and their difference (like pass@k against the mean)
  signal_return, signal_stage  share of the groups in which the team return (stage) is not the same in all games. A group without a difference gives GRPO no learning signal.
  spread_stage                 mean over the groups of the standard deviation of the stage inside the group
  action_entropy, n_distinct_actions, repeat_rate, invalid_rate, say_rate   mean over the games of the executed actions (explore_games.csv)
  n_distinct_obs, unchanged_obs_rate   observation text proxy, see explore_manager.py
  n_cells, cell_entropy, n_states   STATE COVERAGE per game. Distinct map cells the team stood on, entropy (nats) of the visits over the cells (where the agents go), distinct joint states
  group_cells, group_cell_entropy   the same for the cells visited by all games of one map together (how much of the map the sampler explores in total)
  n_item_types, first_item_X, reach_item_X   FIRST TIME EVENTS. Item types held (of wood, stone, coal, iron, diamond), the mean game step of the first time item X was held, games that held it
  distinct_traj_share, traj_edit_distance   TRAJECTORY DIVERSITY between the games of one map. Share of different team action sequences, and the mean normalized edit distance between the
                                            sequences (0 same, 1 completely different). Computed over the games of one map in one rollout, then averaged over the maps
  first_step_stageK, reach_stageK     mean game step of the first time stage K was reached (over the games that reached it), and how many games reached it
  explore/...                  the per update metrics of the hook, the action and say surprisal of the sampler and the learner, the sequence entropy of the action strings"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_study as an  # noqa: E402

N_STAGES = 9


def read_games(folder):
    p = os.path.join(folder, "games.csv")
    return an.read_csv(p) if os.path.exists(p) else []


def read_explore(folder):
    p = os.path.join(folder, "explore_games.csv")
    return an.read_csv(p) if os.path.exists(p) else []


def group_measures(rows):
    """rows are the games of one tag and one update. Returns a dict of group measures."""
    by = defaultdict(list)
    for r in rows:
        key = r.get("map_seed") if r.get("map_seed") not in (None, "") else "slot" + str(r.get("map_slot"))
        by[(r.get("map_slot"), key)].append((float(r["stages"]), float(r["team_return"])))
    out = {"n_games": float(len(rows)), "n_groups": float(len(by))}
    stages = np.array([float(r["stages"]) for r in rows])
    out["mean_stages"] = float(stages.mean()) if len(stages) else float("nan")
    for k in range(1, N_STAGES + 1):
        out[f"stage{k}_rate"] = float((stages >= k).mean()) if len(stages) else float("nan")
    if by:
        best = [max(s for s, _ in v) for v in by.values()]
        mean = [float(np.mean([s for s, _ in v])) for v in by.values()]
        out["best_in_group"] = float(np.mean(best))
        out["mean_in_group"] = float(np.mean(mean))
        out["best_gap"] = out["best_in_group"] - out["mean_in_group"]
        out["signal_return"] = float(np.mean([float(np.var([x for _, x in v]) > 1e-9) for v in by.values()]))
        out["signal_stage"] = float(np.mean([float(np.var([s for s, _ in v]) > 1e-9) for v in by.values()]))
        out["spread_stage"] = float(np.mean([np.std([s for s, _ in v]) for v in by.values()]))
    return out


def edit_distance(a, b):
    """Levenshtein distance of two sequences, one numpy row per element of a (the insertions are resolved with a running minimum)."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float(max(n, m))
    idx = np.arange(m + 1)
    prev = idx.copy()
    bb = np.array(b)
    for i in range(1, n + 1):
        cost = (bb != a[i - 1]).astype(np.int64)
        t = np.empty(m + 1, dtype=np.int64)
        t[0] = i
        t[1:] = np.minimum(prev[1:] + 1, prev[:-1] + cost)
        prev = np.minimum.accumulate(t - idx) + idx
    return float(prev[m])


def group_explore(rows):
    """Measures between the games of one map (a group). rows are the lines of explore_games.csv of one group, one update."""
    out = {}
    seqs = [r["joint_seq"].split() for r in rows if r.get("joint_seq") is not None]
    if len(seqs) >= 2:
        out["distinct_traj_share"] = len({tuple(x) for x in seqs}) / len(seqs)
        codes = {}
        ints = [[codes.setdefault(c, len(codes)) for c in x] for x in seqs]
        d = [edit_distance(ints[i], ints[j]) / max(1, max(len(ints[i]), len(ints[j]))) for i in range(len(ints)) for j in range(i + 1, len(ints))]
        out["traj_edit_distance"] = float(np.mean(d))
    cells = {}
    for r in rows:
        if r.get("cell_counts") not in (None, ""):
            for k, v in json.loads(r["cell_counts"]).items():
                cells[k] = cells.get(k, 0) + v
    if cells:
        tot = sum(cells.values())
        out["group_cells"] = float(len(cells))
        out["group_cell_entropy"] = float(-sum(v / tot * math.log(v / tot) for v in cells.values()))
    return out


def explore_measures(rows):
    out = {}
    if not rows:
        return out
    by = defaultdict(list)
    for r in rows:
        by[(r.get("map_slot"), r.get("map_seed"))].append(r)
    gm = [group_explore(v) for v in by.values()]
    for k in ("distinct_traj_share", "traj_edit_distance", "group_cells", "group_cell_entropy"):
        v = [g[k] for g in gm if k in g]
        if v:
            out[k] = float(np.mean(v))
    for name in ("n_cells", "cell_entropy", "n_states", "n_item_types"):
        v = [float(r[name]) for r in rows if r.get(name) not in (None, "")]
        if v:
            out[name] = float(np.mean(v))
    for item in ("wood", "stone", "coal", "iron", "diamond", "pick1", "pick2", "pick3", "sword1"):
        v = [json.loads(r["first_items"])[item] for r in rows if r.get("first_items") not in (None, "") and item in json.loads(r["first_items"])]
        if v:
            out[f"first_item_{item}"] = float(np.mean(v))
            out[f"reach_item_{item}"] = float(len(v))
    for name in ("action_entropy", "n_distinct_actions", "repeat_rate", "invalid_rate", "n_distinct_obs", "unchanged_obs_rate"):
        out[name] = float(np.mean([float(r[name]) for r in rows]))
    out["say_rate"] = float(np.mean([float(r["n_say"]) / max(1.0, float(r["n_answers"])) for r in rows]))
    for k in range(1, N_STAGES + 1):
        v = [float(r[f"first_step_stage{k}"]) for r in rows if float(r[f"first_step_stage{k}"]) >= 0]
        out[f"reach_stage{k}"] = float(len(v))
        out[f"first_step_stage{k}"] = float(np.mean(v)) if v else float("nan")
    return out


def run_table(folder):
    """List of dicts, one per (tag, update). Joins games.csv, explore_games.csv and the explore/ metrics of run.log."""
    games, ex = read_games(folder), read_explore(folder)
    log = {}
    lp = os.path.join(folder, "run.log")
    if os.path.exists(lp):
        log = an.read_log(lp)
    keys = defaultdict(lambda: defaultdict(list))
    for r in games:
        keys[(r["tag"], int(float(r["update"])))]["g"].append(r)
    for r in ex:
        keys[(r["tag"], int(float(r["update"])))]["e"].append(r)
    rows = []
    for (tag, upd), d in sorted(keys.items()):
        row = {"tag": tag, "update": upd, **group_measures(d["g"]), **explore_measures(d["e"])}
        if tag == "train" and upd in log:
            for k, v in log[upd].items():
                if k.startswith("explore/"):
                    row[k] = v
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = an.find_runs(a.runs)
    out_dir = a.out or os.path.join(a.runs[0], "analysis_explore")
    os.makedirs(out_dir, exist_ok=True)
    allrows, cols = [], ["run", "mode", "seed", "tag", "update"]
    for (kind, mode, seed), folder in sorted(runs.items()):
        if kind != "run":
            continue
        for r in run_table(folder):
            r = {"run": os.path.basename(folder), "mode": mode, "seed": seed, **r}
            allrows.append(r)
            for k in r:
                if k not in cols:
                    cols.append(k)
    with open(os.path.join(out_dir, "explore_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in allrows:
            w.writerow({c: ("" if (isinstance(r.get(c), float) and math.isnan(r[c])) else r.get(c, "")) for c in cols})
    # report. the mean over the training updates of the main measures, one line per run
    main_cols = ["mean_stages", "stage4_rate", "stage5_rate", "stage6_rate", "best_in_group", "best_gap", "signal_return", "signal_stage", "spread_stage", "action_entropy", "repeat_rate",
                 "n_cells", "cell_entropy", "n_item_types", "distinct_traj_share", "traj_edit_distance", "explore/action_surprisal_sampler", "explore/action_seq_entropy"]
    md = ["# Exploration measures, mean over the TRAINING updates of each run", "", "A column is empty when the run did not write the file it comes from (see the header of explore_metrics.py).", "",
          "| run | n updates | " + " | ".join(main_cols) + " |", "|---|---|" + "---|" * len(main_cols)]
    by_run = defaultdict(list)
    for r in allrows:
        if r["tag"] == "train":
            by_run[r["run"]].append(r)
    for run, rs in by_run.items():
        cells = []
        for c in main_cols:
            v = [x[c] for x in rs if c in x and x[c] == x[c]]
            cells.append(f"{np.mean(v):.3f}" if v else "")
        md.append(f"| {run} | {len(rs)} | " + " | ".join(cells) + " |")
    md += ["", "The training groups are the 10 games of one map in one rollout. Compare runs only when they were played on the same maps in the same order (seed kind order in the study).",
           "No test of significance is made here. These are descriptive measures."]
    with open(os.path.join(out_dir, "explore_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {len(allrows)} lines for {len(by_run)} runs to {out_dir}")


if __name__ == "__main__":
    main()
