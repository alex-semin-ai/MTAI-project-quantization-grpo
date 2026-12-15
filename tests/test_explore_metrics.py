"""Test of explore_metrics.py on a made-up run folder. Usage  python tests/test_explore_metrics.py"""
import csv
import math
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import explore_metrics as em  # noqa: E402

FAILED = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        FAILED.append(name)


with tempfile.TemporaryDirectory() as d:
    # update 1, two maps. map A games stages 1,3,5 (returns differ), map B games stages 2,2,2 (returns equal). update 2 one map, stages 4,4
    rows = [("train", 1, 0, 0, 100, 1, 1.0), ("train", 1, 1, 0, 100, 3, 3.0), ("train", 1, 2, 0, 100, 5, 5.0),
            ("train", 1, 3, 1, 200, 2, 2.0), ("train", 1, 4, 1, 200, 2, 2.0), ("train", 1, 5, 1, 200, 2, 2.0),
            ("train", 2, 0, 0, 100, 4, 4.0), ("train", 2, 1, 0, 100, 4, 4.5), ("val", 2, 0, 0, 100, 9, 9.0)]
    with open(os.path.join(d, "games.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "update", "game", "map_slot", "map_seed", "stages", "won", "team_return", "steps"])
        for tag, u, g, slot, seed, st, ret in rows:
            w.writerow([tag, u, g, slot, seed, st, int(st == 9), ret, 150])
    t = {r["update"]: r for r in em.run_table(d) if r["tag"] == "train"}
    r1 = t[1]
    check("stage reach rates are the share of games with stages >= k", abs(r1["stage1_rate"] - 1.0) < 1e-9 and abs(r1["stage3_rate"] - 2 / 6) < 1e-9 and abs(r1["stage5_rate"] - 1 / 6) < 1e-9 and r1["stage6_rate"] == 0.0, r1)
    check("best stage in a group, mean in a group and their gap", abs(r1["best_in_group"] - 3.5) < 1e-9 and abs(r1["mean_in_group"] - 2.5) < 1e-9 and abs(r1["best_gap"] - 1.0) < 1e-9, r1)
    check("a group with equal returns gives no signal, one with different returns does", abs(r1["signal_return"] - 0.5) < 1e-9 and abs(r1["signal_stage"] - 0.5) < 1e-9, r1)
    check("spread of the stage inside the groups", abs(r1["spread_stage"] - (math.sqrt(8 / 3) + 0.0) / 2) < 1e-9, r1["spread_stage"])
    check("the validation rows are separate from the training rows", ("val", 2) in {(r["tag"], r["update"]) for r in em.run_table(d)} and t[2]["n_games"] == 2.0)
    check("without explore_games.csv and run.log the explore columns are absent", "action_entropy" not in r1 and not any(k.startswith("explore/") for k in r1))
    # explore file and log
    with open(os.path.join(d, "explore_games.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "update", "game", "map_slot", "map_seed", "n_steps", "n_answers", "n_say", "action_entropy", "n_distinct_actions", "repeat_rate", "invalid_rate", "n_distinct_obs",
                    "unchanged_obs_rate"] + [f"first_step_stage{k}" for k in range(1, 10)] + ["action_counts"])
        w.writerow(["train", 1, 0, 0, 100, 10, 30, 3, 1.0, 4, 0.5, 0.1, 7, 0.2] + [5, -1, -1, -1, -1, -1, -1, -1, -1] + ["{}"])
        w.writerow(["train", 1, 1, 0, 100, 10, 30, 9, 2.0, 6, 0.3, 0.3, 9, 0.4] + [7, 9, -1, -1, -1, -1, -1, -1, -1] + ["{}"])
    with open(os.path.join(d, "run.log"), "w") as f:
        f.write("step:1 - actor/entropy_loss:0.9 - explore/action_surprisal_sampler:0.42 - explore/action_seq_entropy:1.5\n")
    r1b = {r["update"]: r for r in em.run_table(d) if r["tag"] == "train"}[1]
    check("the explore file gives the means over the games", abs(r1b["action_entropy"] - 1.5) < 1e-9 and abs(r1b["repeat_rate"] - 0.4) < 1e-9 and abs(r1b["say_rate"] - (3 / 30 + 9 / 30) / 2) < 1e-9, r1b)
    check("the first step of a stage is averaged over the games that reached it", r1b["first_step_stage1"] == 6.0 and r1b["reach_stage1"] == 2.0 and r1b["first_step_stage2"] == 9.0 and r1b["reach_stage2"] == 1.0)
    check("the hook metrics of the log are joined by the update", abs(r1b.get("explore/action_surprisal_sampler", -1) - 0.42) < 1e-9 and abs(r1b.get("explore/action_seq_entropy", -1) - 1.5) < 1e-9, r1b)

# trajectory diversity, state coverage and first time events
import json
check("edit distance of equal, one changed, and different length sequences", em.edit_distance([1, 2, 3], [1, 2, 3]) == 0 and em.edit_distance([1, 2, 3], [1, 9, 3]) == 1 and em.edit_distance([1, 2, 3], [1, 2]) == 1 and em.edit_distance([], [1, 2]) == 2)
check("edit distance on more cases", all(em.edit_distance(a_, b_) == ref for a_, b_, ref in [([1, 2, 3, 4], [2, 3, 4, 5], 2), ([5, 5, 5], [1, 1, 1], 3), ([1, 2, 1, 2, 1], [2, 1, 2], 2)]))
mk = lambda seq, cells, items: {"map_slot": "0", "map_seed": "7", "joint_seq": seq, "cell_counts": json.dumps(cells), "first_items": json.dumps(items), "n_cells": str(len(cells)), "cell_entropy": "1.0", "n_states": "4",
                                 "n_item_types": str(len(items))}
g = [mk("a b c d", {"1,1": 2, "1,2": 2}, {"wood": 3}), mk("a b x d", {"1,2": 2, "2,2": 2}, {"wood": 5, "stone": 9}), mk("a b c d", {"1,1": 1, "3,3": 3}, {})]
r = em.group_explore(g)
check("share of distinct action sequences and the mean normalized edit distance of a group", abs(r["distinct_traj_share"] - 2 / 3) < 1e-9 and abs(r["traj_edit_distance"] - (0.25 + 0.0 + 0.25) / 3) < 1e-9, r)
merged = {"1,1": 3, "1,2": 4, "2,2": 2, "3,3": 3}
tot = sum(merged.values())
check("cells and entropy of the visits merged over the games of a group", r["group_cells"] == 4 and abs(r["group_cell_entropy"] + sum(v / tot * math.log(v / tot) for v in merged.values())) < 1e-9, r)
m = em.explore_measures([{**x, "tag": "train", "update": "1", "action_entropy": "1", "n_distinct_actions": "1", "repeat_rate": "0", "invalid_rate": "0", "n_distinct_obs": "1", "unchanged_obs_rate": "0", "n_say": "0", "n_answers": "1",
                          **{f"first_step_stage{k}": "-1" for k in range(1, 10)}} for x in g])
check("first time events of the items, mean step over the games that held the item and their number", m["first_item_wood"] == 4.0 and m["reach_item_wood"] == 2.0 and m["first_item_stone"] == 9.0 and "first_item_coal" not in m, m)
check("mean cells, states and item types per game", abs(m["n_cells"] - 2.0) < 1e-9 and m["n_states"] == 4.0 and abs(m["n_item_types"] - 1.0) < 1e-9, m)

print("\n" + ("ALL PASSED" if not FAILED else "FAILED " + str(FAILED)))
sys.exit(1 if FAILED else 0)
