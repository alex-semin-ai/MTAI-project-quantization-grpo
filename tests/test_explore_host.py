"""Test of explore_host.py. The patched GameHost must add the key state (positions and inventories) to the result of reset() and step() and change nothing else.
The game engine is replaced by a script, the real host.py of the folder grpo is used as it is. Usage  python tests/test_explore_host.py"""
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import explore_host as eh  # noqa: E402

FAILED = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        FAILED.append(name)


classic = (HERE.parent / "grpo" / "craftax_verl" / "host.py").read_text(encoding="utf-8")
new = eh.patch_host_text(classic)
check("the patch adds the state code and the classic file is untouched", "def _state(" in new and "def _state(" not in classic and new != classic)
try:
    eh.patch_host_text(classic.replace("    def reset(self, items):", "    def reset2(self, items):"))
    check("a changed host.py stops the patch", False)
except AssertionError:
    check("a changed host.py stops the patch", True)


def load(text):
    d = tempfile.mkdtemp()
    p = Path(d) / "host_mod.py"
    p.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("host_mod", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def line(agent, r, c, wood=0, stone=0, coal=0, iron=0, diamond=0, pick=0, sword=0):
    return (f"step 3 of 150\nyou are agent_{agent} (gatherer) pos=({r},{c}) facing=up front=grass alive=true health=9 wood={wood} stone={stone} coal={coal} iron={iron} "
            f"diamond={diamond} pickaxe={pick} sword={sword} table_in_reach=false sleeping=false energy=9\nmap legend\n...")


class FakeGame:
    def __init__(self, payload):
        self.payload = payload
        self.done = False
        self.result = {"ended": None, "steps": 4}

    def start(self):
        return self.payload

    def step(self, replies):
        return self.payload

    def last_rows(self):
        return [{"chain": {"COLLECT_WOOD": True, "COLLECT_DIAMOND": False}}]

    def team_reward(self):
        return 1.0


payload = {"users": [line(0, 4, 5, wood=2, pick=1), line(1, 6, 7, stone=1, sword=1), "x"], "alive": [True, True, False]}


def make(mod):
    h = object.__new__(mod.GameHost)
    h.games = {}
    h.sw = types.SimpleNamespace(StepwiseGame=lambda cd, env, goal, seed, max_steps=150: FakeGame(payload), make_replies=lambda answers, alive: answers)
    h.cd = h.env = None
    h.max_steps = 150
    h._texts = lambda p: ["t0", "t1", "agent is down"]
    h._readable = lambda a: True
    return h


h_new = make(load(new))
out = h_new.reset([(0, 11)])
check("reset returns the positions and the inventories of the agents that are alive", out[0]["state"] == {"pos": [[4, 5], [6, 7], None], "inv": [[2, 0, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 0, 1], None]}, out[0].get("state"))
res = h_new.step([(0, ["a", "b", "c"])])
check("step returns the state too", res[0]["state"] == out[0]["state"], res[0].get("state"))
json.dumps(res)
json.dumps(out)
check("the result is serializable (the host talks through a JSON pipe)", True)
h_old = make(load(classic))
out_o = h_old.reset([(0, 11)])
res_o = h_old.step([(0, ["a", "b", "c"])])
strip = lambda d: {k: v for k, v in d.items() if k != "state"}
check("everything else in the results is the same as with the classic host", strip(out[0]) == strip(out_o[0]) and strip(res[0]) == strip(res_o[0]), (res[0], res_o[0]))
done_game = FakeGame(payload)
done_game.done = True
h_new.games[0] = done_game
res_d = h_new.step([(0, ["a", "b", "c"])])
check("the step that ends the game has no state (no prompt any more)", "state" not in res_d[0])

print("\n" + ("ALL PASSED" if not FAILED else "FAILED " + str(FAILED)))
sys.exit(1 if FAILED else 0)
