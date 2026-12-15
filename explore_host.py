"""Adds the position and the inventory of every agent to what GameHost (craftax_verl/host.py) returns, for the state measures of explore_manager.py. Applied to the text of host.py while
the fast notebook is built (make_fast_notebook.py). The file of the classic folder is never changed. Nothing in the game, the prompts or the rewards changes, the host only reads the
status line of the raw prompt of every agent that is alive, the line  you are agent_0 (role) pos=(r,c) facing=... health=.. wood=.. stone=.. coal=.. iron=.. diamond=.. pickaxe=.. sword=..
(the same line that parse_prompt.py of the renderer reads).
New key of the result of reset() (per game) and step() (per game, not in the step that ends the game)
  state = {"pos": [[r, c] or None, ...3], "inv": [[wood, stone, coal, iron, diamond, pickaxe, sword] or None, ...3]}      None for an agent that is down
The manager ignores a result without the key, so a host that is not patched still works."""
MARK = "[craftax fast patch]"

HELPER_ANCHOR = "    def reset(self, items):\n"
HELPER = (
    '    def _state(self, payload):  # ' + MARK + ' position and inventory of the agents that are alive, read only\n'
    '        import re\n'
    '        rx = re.compile(r"pos=\\((\\d+),(\\d+)\\).*? wood=(\\d+) stone=(\\d+) coal=(\\d+) iron=(\\d+) diamond=(\\d+) pickaxe=(\\d+) sword=(\\d+)")\n'
    '        pos, inv = [], []\n'
    '        for i in range(3):\n'
    '            m = None\n'
    '            if payload["alive"][i]:\n'
    '                lines = str(payload["users"][i]).split(chr(10))\n'
    '                m = rx.search(lines[1]) if len(lines) > 1 else None\n'
    '            pos.append([int(m.group(1)), int(m.group(2))] if m else None)\n'
    '            inv.append([int(m.group(k)) for k in range(3, 10)] if m else None)\n'
    '        return {"pos": pos, "inv": inv}\n'
    '\n'
) + HELPER_ANCHOR

RESET_ANCHOR = '            out[gid] = {"texts": self._texts(payload), "alive": list(payload["alive"])}\n'
RESET_NEW = '            out[gid] = {"texts": self._texts(payload), "alive": list(payload["alive"]), "state": self._state(payload)}  # ' + MARK + '\n'

STEP_ANCHOR = '                res["alive_after"] = list(payload["alive"])\n                res["texts"] = self._texts(payload)\n'
STEP_NEW = STEP_ANCHOR + '                res["state"] = self._state(payload)  # ' + MARK + '\n'


def patch_host_text(text):
    """Returns the text of host.py with the state added. Stops when an anchor is not found exactly once (another version of host.py)."""
    for name, a in (("reset", HELPER_ANCHOR), ("reset result", RESET_ANCHOR), ("step result", STEP_ANCHOR)):
        n = text.count(a)
        assert n == 1, f"FAILED the anchor {name} was found {n} times in host.py, expected 1"
    new = text.replace(HELPER_ANCHOR, HELPER).replace(RESET_ANCHOR, RESET_NEW).replace(STEP_ANCHOR, STEP_NEW)
    compile(new, "host.py", "exec")
    return new
