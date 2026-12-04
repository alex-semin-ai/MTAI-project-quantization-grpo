"""Checks that the fast runs play the same maps as the original GRPO run (hs32_g10_lr1e-05, env.seed=0, 8 maps per update, split.json of the repository).
The map order is made by CraftaxVectorEnv._next_maps of experiment_results/grpo/craftax_verl/manager.py (the classic file, imported as text, not changed). The test
  1. rebuilds the train map sequence of 20 updates with env.seed=0, the way the original run did, and with the seed that the fast notebook gives (read from the notebook cells), and compares,
  2. shows that another env.seed would give another order (so the check can fail),
  3. checks that the validation environment does not shuffle and plays the same 15 maps in every validation,
  4. checks that a resumed run (CRAFTAX_SKIP_UPDATES) goes on with the maps after the finished updates.
Usage  python tests/test_same_maps.py"""
import json
import random
import re
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

FAILED = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        FAILED.append(name)


# the manager of the classic folder, with the game engine and verl imports stubbed
sys.modules["craftax_verl"] = types.ModuleType("craftax_verl")
sys.modules["craftax_verl"].__path__ = []
host = types.ModuleType("craftax_verl.host")
host.PLACEHOLDER, host.GameHost = "x", object
sys.modules["craftax_verl.host"] = host
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("craftax_verl.manager", ROOT / "grpo" / "craftax_verl" / "manager.py")
mgr = importlib.util.module_from_spec(spec)
sys.modules["craftax_verl.manager"] = mgr
spec.loader.exec_module(mgr)

split = json.loads((ROOT / "frozen" / "build14b_teacher" / "renderer" / "split.json").read_text(encoding="utf-8"))
check("the split has train and val maps", len(split["train"]) > 8 and len(split["val"]) == 15, (len(split["train"]), len(split["val"])))


def env(seed_list, env_num, shuffle, rng_seed, skip=0):
    e = mgr.CraftaxVectorEnv.__new__(mgr.CraftaxVectorEnv)         # no game processes, only the map order
    e.seed_list, e.env_num, e.shuffle, e.rng, e.queue = list(seed_list), env_num, shuffle, random.Random(rng_seed), []
    for _ in range(skip):
        e._next_maps()
    return e


def sequence(seed, updates=20, skip=0):
    e = env(split["train"], 8, True, seed, skip)
    return [e._next_maps() for _ in range(updates)]


# the seed of the fast notebook, read from the generated command
nb = json.load(open(HERE / "kaggle_grpo_fast_quant.ipynb", encoding="utf-8"))
prep = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("# PREPARE THE COMMAND"))
seeds_in_cmd = re.findall(r'"env\.seed=(\d+)"|f"env\.seed=\{(\w+)\}"', prep)
check("the prepare cell sets env.seed from ENV_SEED, which is SEED for SEED_KIND order and 0 for SEED_KIND vllm", seeds_in_cmd == [("", "ENV_SEED")], seeds_in_cmd)
orig = sequence(0)
fast = {s: sequence(s) for s in (0, 1)}                          # env.seed is SEED (SEED_KIND order)
check("SEED 0 plays the maps of the original run, update by update", fast[0] == orig)
n_train = len(split["train"])
first_epoch = {s_: [m for u in sequence(s_, -(-n_train // 8) + 1) for m in u][:n_train] for s_ in (0, 1)}
check("SEED 1 plays every training map once in its first epoch, like SEED 0, in another order", sorted(first_epoch[0]) == sorted(first_epoch[1]) == sorted(split["train"]) and first_epoch[0] != first_epoch[1])
n_pass = len(split["train"]) // 8
used = [m for u in sequence(0, n_pass) for m in u]
check("the first updates play every map once before any map repeats (a shuffled queue)", len(set(used)) == len(used) == 8 * n_pass, (len(set(used)), len(used)))
check("another env.seed would give another order, so the check can fail", sequence(1) != orig)
v1, v2 = env(split["val"], 45, False, 1000)._next_maps(), env(split["val"], 45, False, 1000)._next_maps()
check("the validation maps are the 15 maps of the val list, in the same order every time", v1 == v2 and v1[:15] == list(split["val"]) and v1[15:30] == list(split["val"]), v1[:3])
check("the validation does not depend on env.seed", env(split["val"], 45, False, 1000)._next_maps() == env(split["val"], 45, False, 5)._next_maps())
check("a resumed run goes on with the maps after the finished updates", sequence(0, 5, skip=15) == orig[15:20])

print("\nALL PASSED" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
