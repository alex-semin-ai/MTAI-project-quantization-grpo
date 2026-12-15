"""Test of explore_manager.py. The patched manager must write one line per game to CRAFTAX_EXPLORE_FILE with the right numbers, change nothing without the variable, and not change
what reset(), step() and success_evaluator() return. The classic manager.py in the folder grpo is used as it is (the real file), the game host is replaced by a script.
Usage  python tests/test_explore_manager.py"""
import csv
import importlib.util
import json
import math
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import explore_manager as em  # noqa: E402
import manager_games as mg  # noqa: E402

FAILED = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        FAILED.append(name)


classic = (HERE.parent / "grpo" / "craftax_verl" / "manager.py").read_text(encoding="utf-8")
new = em.patch_manager_text(mg.patch_manager_text(classic))          # the order of the notebook build, the games file first
check("the patch adds the explore code and keeps the games file code", "CRAFTAX_EXPLORE_FILE" in new and "CRAFTAX_GAMES_FILE" in new and new != classic)
check("the classic file in the folder grpo is untouched", "CRAFTAX_EXPLORE_FILE" not in classic)
for bad in (classic.replace("self.game_return[gid] += r[\"reward\"]", "self.game_return[gid] += r[\"reward\"] + 0"), classic.replace("texts = [None] * n", "texts = [None] * (n)")):
    try:
        em.patch_manager_text(bad)
        check("a changed manager.py stops the patch", False)
    except AssertionError:
        check("a changed manager.py stops the patch", True)


def load(text):
    d = tempfile.mkdtemp()
    pkg = Path(d) / "craftax_verl"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "manager.py").write_text(text, encoding="utf-8")
    sys.path.insert(0, d)
    for k in [k for k in sys.modules if k.startswith("craftax_verl")]:
        del sys.modules[k]
    pm = types.ModuleType("craftax_verl")
    pm.__path__ = [str(pkg)]
    sys.modules["craftax_verl"] = pm
    stub = types.ModuleType("craftax_verl.host")
    stub.PLACEHOLDER, stub.GameHost = "x", object
    sys.modules["craftax_verl.host"] = stub
    spec = importlib.util.spec_from_file_location("craftax_verl.manager", pkg / "manager.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["craftax_verl.manager"] = mod
    spec.loader.exec_module(mod)
    return mod


GAMES, G = 2, 2
INIT = {0: {"pos": [[1, 1], [2, 2], [3, 3]], "inv": [[0] * 7] * 3}, 1: {"pos": [[5, 5], [5, 6], [5, 7]], "inv": [[0] * 7] * 3}}
S1 = {"pos": [[1, 2], [2, 2], [3, 3]], "inv": [[1, 0, 0, 0, 0, 0, 0], [0] * 7, [0] * 7]}
S2 = {"pos": [[1, 2], [2, 3], [3, 3]], "inv": [[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0]]}
SCRIPT = {   # per game, per step, the three answers and the result of the host
    0: [(["act left", "act left\nsay hi", "act do"], {"reward": 0.0, "done": False, "won": False, "stages": 0, "steps": 1, "valid": [True, True, False], "chain": [False] * 9, "texts": ["A", "B", "C"], "state": S1}),
        (["act left", "act up", "act do"], {"reward": 1.0, "done": False, "won": False, "stages": 1, "steps": 2, "valid": [True, True, True], "chain": [True] + [False] * 8, "texts": ["A", "B2", "C2"], "state": S2}),
        (["act noop", "act up", "act do"], {"reward": 1.0, "done": True, "won": False, "stages": 2, "steps": 3, "valid": [True, True, True], "chain": [True, True] + [False] * 7, "texts": ["x", "x", "x"]})],
    1: [(["act up"] * 3, {"reward": 0.0, "done": False, "won": False, "stages": 0, "steps": 1, "valid": [True] * 3, "chain": [False] * 9, "texts": ["P", "Q", "R"], "state": INIT[1]}),
        (["act up"] * 3, {"reward": 0.0, "done": False, "won": False, "stages": 0, "steps": 2, "valid": [True] * 3, "chain": [False] * 9, "texts": ["P", "Q", "R"], "state": INIT[1]}),
        (["act up"] * 3, {"reward": 0.0, "done": True, "won": False, "stages": 0, "steps": 3, "valid": [True] * 3, "chain": [False] * 9, "texts": ["x", "x", "x"]})],
}


def play(mod, env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        s = types.SimpleNamespace()
        step_i = {"i": 0}

        class Envs:
            games, N, G = GAMES, 3 * GAMES, G
            map_seeds = [11, 11]

            def reset(self_):
                return {g: {"texts": ["A", "B", "C"] if g == 0 else ["P", "Q", "R"], "state": INIT[g]} for g in range(GAMES)}

            def step(self_, by_game):
                i = step_i["i"]
                step_i["i"] += 1
                assert all(by_game[g] == SCRIPT[g][i][0] for g in by_game)
                return {g: SCRIPT[g][i][1] for g in by_game}

        s.envs = Envs()
        s.tag, s.max_steps, s.rollout_step, s.rollout_started, s.inside_s, s.outside_s, s.exit_time = "val", 150, 0, 0.0, 0.0, 0.0, None
        mod.write_progress = lambda *a, **k: None
        mod.write_event = lambda *a, **k: None
        mod._timing = lambda *a, **k: None
        first_out = mod.CraftaxEnvironmentManager.reset(s)
        outs = []
        for i in range(3):
            answers = [a for g in range(GAMES) for a in SCRIPT[g][i][0]]
            outs.append(mod.CraftaxEnvironmentManager.step(s, answers))
        ev = mod.CraftaxEnvironmentManager.success_evaluator(s, total_batch_list=[None] * 6, episode_rewards=np.zeros(6))
        return first_out, outs, ev
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "explore.csv")
    mod_new = load(new)
    mod_new._ROLLOUTS["train"] = 4
    out_new = play(mod_new, {"CRAFTAX_EXPLORE_FILE": f})
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    check("two lines, one per game", len(rows) == 2 and [r["game"] for r in rows] == ["0", "1"], rows)
    r0, r1 = rows
    check("tag, update, map slot and map seed", r0["tag"] == "val" and r0["update"] == "4" and r0["map_seed"] == "11" and r1["map_slot"] == "0", r0)
    check("steps and answers", r0["n_steps"] == "3" and r0["n_answers"] == "9" and r0["n_say"] == "1", r0)
    c0 = {"act left": 3, "act do": 3, "act up": 2, "act noop": 1}
    ent = -sum(v / 9 * math.log(v / 9) for v in c0.values())
    check("the action counts and their entropy", json.loads(r0["action_counts"]) == c0 and abs(float(r0["action_entropy"]) - ent) < 1e-5 and r0["n_distinct_actions"] == "4", r0)
    check("game 1 does the same action all the time, entropy 0 and every answer repeats the previous one", float(r1["action_entropy"]) == 0.0 and r1["n_distinct_actions"] == "1" and abs(float(r1["repeat_rate"]) - 6 / 9) < 1e-6, r1)
    # repeats of game 0. agent 0 left,left,noop (1 repeat), agent 1 left,up,up (1), agent 2 do,do,do (2) -> 4 of 9
    check("repeat rate counts an action equal to the previous one of the same agent", abs(float(r0["repeat_rate"]) - 4 / 9) < 1e-6, r0["repeat_rate"])
    check("invalid rate", abs(float(r0["invalid_rate"]) - 1 / 9) < 1e-6 and float(r1["invalid_rate"]) == 0.0, r0["invalid_rate"])
    check("first step of each stage", [r0[f"first_step_stage{k}"] for k in (1, 2, 3)] == ["2", "3", "-1"], [r0[f"first_step_stage{k}"] for k in (1, 2, 3)])
    # observations of game 0 (the finished step with placeholder texts is not counted). reset A,B,C then A,B,C then A,B2,C2 -> 5 distinct, unchanged 4 of 6 agent steps
    check("distinct observations and the share of unchanged ones", r0["n_distinct_obs"] == "5" and abs(float(r0["unchanged_obs_rate"]) - 4 / 6) < 1e-6, (r0["n_distinct_obs"], r0["unchanged_obs_rate"]))
    check("game 1 sees three different texts and never a change", r1["n_distinct_obs"] == "3" and float(r1["unchanged_obs_rate"]) == 1.0, r1)
    cents = -sum(c / 9 * math.log(c / 9) for c in (1, 2, 3, 2, 1))
    check("state coverage of game 0, cells, entropy of the visits and joint states", r0["n_cells"] == "5" and abs(float(r0["cell_entropy"]) - cents) < 1e-5 and r0["n_states"] == "3" and json.loads(r0["cell_counts"]) == {"1,1": 1, "2,2": 2, "3,3": 3, "1,2": 2, "2,3": 1}, (r0["n_cells"], r0["cell_entropy"], r0["n_states"], r0["cell_counts"]))
    check("game 1 stands still, 3 cells with equal visits, one state", r1["n_cells"] == "3" and abs(float(r1["cell_entropy"]) - math.log(3)) < 1e-5 and r1["n_states"] == "1", r1)
    check("first time events of the items and the number of item types", json.loads(r0["first_items"]) == {"wood": 1, "stone": 2, "pick1": 2} and r0["n_item_types"] == "2" and r1["first_items"] == "{}" and r1["n_item_types"] == "0", (r0["first_items"], r0["n_item_types"]))
    import zlib
    code = lambda lines: "%08x" % (zlib.crc32("|".join(lines).encode("utf-8")) & 0xffffffff)
    check("joint_seq has one crc32 code per game step of the three action lines", r0["joint_seq"].split() == [code(["act left", "act left", "act do"]), code(["act left", "act up", "act do"]), code(["act noop", "act up", "act do"])], r0["joint_seq"])
    # the same run with the unpatched manager and with the variable not set
    mod_old = load(classic)
    out_old = play(mod_old, {})
    mod_new2 = load(new)
    f2 = os.path.join(d, "not_written.csv")
    out_off = play(mod_new2, {})
    check("without the variable no file is written", not os.path.exists(f2) and len(os.listdir(d)) == 1)

    def same(a, b):
        return json.dumps(a, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x), sort_keys=True) == json.dumps(b, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x), sort_keys=True)

    check("reset, step and success_evaluator return the same as the classic manager (with the file on)", same(out_new, out_old))
    check("reset, step and success_evaluator return the same as the classic manager (with the file off)", same(out_off, out_old))

print("\n" + ("ALL PASSED" if not FAILED else "FAILED " + str(FAILED)))
sys.exit(1 if FAILED else 0)
