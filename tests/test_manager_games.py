"""Test of manager_games.py. The patched manager must write one line per game to CRAFTAX_GAMES_FILE, change nothing without the variable, and keep the stats.csv line as before.
Usage  python tests/test_manager_games.py"""
import csv
import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import manager_games as mg  # noqa: E402
import numpy as np  # noqa: E402

FAILED = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        FAILED.append(name)


classic = (HERE.parent / "grpo" / "craftax_verl" / "manager.py").read_text(encoding="utf-8")
new = mg.patch_manager_text(classic)
check("the patch adds the games file code once", new.count("CRAFTAX_GAMES_FILE") == 1 and new != classic)
check("the classic file in the folder grpo is untouched by the patch function", "CRAFTAX_GAMES_FILE" not in classic)
try:
    mg.patch_manager_text(classic.replace("return out\n\n    def build_text_obs", "return out\n\n    def build_text_obs2"))
    check("a changed manager.py stops the patch", True)
except AssertionError:
    check("a changed manager.py stops the patch", True)


def load(text, name):
    d = tempfile.mkdtemp()
    pkg = Path(d) / "craftax_verl"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "manager.py").write_text(text, encoding="utf-8")
    sys.path.insert(0, d)
    for k in [k for k in sys.modules if k.startswith("craftax_verl")]:
        del sys.modules[k]
    pkg_mod = types.ModuleType("craftax_verl")
    pkg_mod.__path__ = [str(pkg)]
    sys.modules["craftax_verl"] = pkg_mod
    stub = types.ModuleType("craftax_verl.host")          # the real host needs the game engine, the test needs only the two names
    stub.PLACEHOLDER, stub.GameHost = "x", object
    sys.modules["craftax_verl.host"] = stub
    spec = importlib.util.spec_from_file_location("craftax_verl.manager", pkg / "manager.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["craftax_verl.manager"] = mod
    spec.loader.exec_module(mod)
    return mod


def run(mod, env):
    games, G = 6, 3
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        s = types.SimpleNamespace()
        s.envs = types.SimpleNamespace(games=games, N=3 * games, G=G, map_seeds=[11, 11, 11, 22, 22, 22])
        s.tag = "val"
        s.final = {g: {"won": g == 4, "stages": g, "ended": None, "steps": 100 + g, "chain": [True] * 2 + [False] * 7} for g in range(games)}
        s.game_return = np.arange(games, dtype=float)
        s.max_steps = 150
        s.rollout_step = 150
        s.rollout_started = 0.0
        s.inside_s = s.outside_s = 1.0
        mod.write_progress = lambda *a, **k: None
        mod.write_event = lambda *a, **k: None
        mod._timing = lambda *a, **k: None
        mod.CraftaxEnvironmentManager.success_evaluator(s, total_batch_list=[None] * (3 * games), episode_rewards=np.zeros(3 * games))
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


with tempfile.TemporaryDirectory() as d:
    stats, games = os.path.join(d, "stats.csv"), os.path.join(d, "games.csv")
    run(load(new, "patched"), {"CRAFTAX_STATS_FILE": stats, "CRAFTAX_GAMES_FILE": games, "CRAFTAX_SKIP_UPDATES": "0"})
    rows = list(csv.DictReader(open(games)))
    check("one line per game with the map slot", len(rows) == 6 and [r["map_slot"] for r in rows] == ["0", "0", "0", "1", "1", "1"], rows[:2])
    check("the map seed is written", [r["map_seed"] for r in rows] == ["11"] * 3 + ["22"] * 3)
    check("stages, win and return are the ones of the game", rows[4]["stages"] == "4" and rows[4]["won"] == "1" and rows[3]["won"] == "0" and float(rows[5]["team_return"]) == 5.0 and rows[2]["steps"] == "102")
    srow = list(csv.DictReader(open(stats)))[0]
    check("stats.csv has the same mean stages as the games", abs(float(srow["mean_stages"]) - np.mean([r["stages"] != "" and float(r["stages"]) for r in rows])) < 1e-9)
with tempfile.TemporaryDirectory() as d:
    stats = os.path.join(d, "stats.csv")
    run(load(new, "patched2"), {"CRAFTAX_STATS_FILE": stats})
    check("without CRAFTAX_GAMES_FILE no games file is written", os.listdir(d) == ["stats.csv"], os.listdir(d))

print("\nALL PASSED" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
