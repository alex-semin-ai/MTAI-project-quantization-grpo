"""Adds a per-game exploration file to craftax_verl/manager.py, for the exploration measures of explore_metrics.py. Applied to the text of manager.py while the fast notebook is built
(make_fast_notebook.py), exactly like manager_games.py. The file of the classic folder is never changed. Nothing happens without the environment variable CRAFTAX_EXPLORE_FILE, and
the game, the rewards and the answers are only read, never changed. The state columns need the host patch of explore_host.py (position and inventory), without it they stay empty.
One line per game and rollout (the training rollouts and the validations, tag train or val). Columns
  tag, update, game, map_slot, map_seed        the same meaning as in games.csv, so the two files can be joined on (tag, update, game)
  n_steps                                      game steps played
  n_answers, n_say                             answers of the three agents summed over the steps, and how many of them have a say line
  action_entropy                               entropy (nats) of the distribution of the executed action lines ("act left" and so on) over the whole game, three agents together
  n_distinct_actions, repeat_rate, invalid_rate  different action lines used, share of answers equal to the previous one of the same agent, share of answers marked not valid
  n_distinct_obs, unchanged_obs_rate           different observation texts an agent got, share of steps where the text did not change (if the text holds a step counter n_distinct_obs
                                               is close to n_steps and says little, the cells and states below do not depend on the text)
  STATE COVERAGE (needs the host patch)
  n_cells                                      number of different map cells (r, c) the three agents stood on during the game
  cell_entropy                                 entropy (nats) of the distribution of the visits over the cells (every alive agent adds one visit of its cell per step). The entropy of WHERE
                                               the agents go. A team that walks up and down one corridor has a low value, a team that sweeps the map a high one.
  n_states                                     number of different joint game states (positions and inventories of the three agents) seen in the game
  FIRST TIME EVENTS
  first_step_stage1 .. first_step_stage9       the game step at which each chain stage was first reached, -1 if never
  n_item_types                                 how many of wood, stone, coal, iron, diamond the team ever held (the best of the three agents)
  first_items                                  JSON, the game step at which each of wood, stone, coal, iron, diamond, pick1, pick2, pick3, sword1 was first held by any agent
  TRAJECTORY (for the diversity between the games of one map, computed in explore_metrics.py)
  joint_seq                                    the executed actions of the team, one 8-digit hex code per game step (crc32 of the three action lines), separated by spaces
  action_counts, cell_counts                   JSON, the counts of the action lines and of the visits per cell "r,c"
"""
MARK = "[craftax fast patch]"

HELPER_ANCHOR = "class CraftaxEnvironmentManager(EnvironmentManagerBase):\n"

HELPER = (
    '# ' + MARK + ' exploration tracking, read only\n'
    'EX_ITEMS = ["wood", "stone", "coal", "iron", "diamond"]\n'
    'EX_FIRST_NAMES = EX_ITEMS + ["pick1", "pick2", "pick3", "sword1"]\n'
    '\n'
    '\n'
    'def _ex_first_line(answer):\n'
    '    for line in str(answer).replace(chr(13), "").split(chr(10)):\n'
    '        if line.strip():\n'
    '            return line.strip().lower()[:24]\n'
    '    return ""\n'
    '\n'
    '\n'
    'def _ex_has_say(answer):\n'
    '    return any(l.strip().lower().startswith("say") for l in str(answer).split(chr(10))[1:])\n'
    '\n'
    '\n'
    'def _ex_new(n_stages):\n'
    '    return {"steps": 0, "answers": 0, "say": 0, "invalid": 0, "repeat": 0, "counts": {}, "last": [None, None, None], "obs": [set(), set(), set()], "last_obs": [None, None, None],\n'
    '            "unchanged": 0, "obs_steps": 0, "first": [-1] * n_stages, "cells": {}, "states": set(), "first_items": {}, "have_state": False, "seq": []}\n'
    '\n'
    '\n'
    'def _ex_obs(ex, texts):\n'
    '    for k in range(3):\n'
    '        h = hash(texts[k])\n'
    '        ex["obs"][k].add(h)\n'
    '        if ex["last_obs"][k] is not None:\n'
    '            ex["obs_steps"] += 1\n'
    '            if ex["last_obs"][k] == h:\n'
    '                ex["unchanged"] += 1\n'
    '        ex["last_obs"][k] = h\n'
    '\n'
    '\n'
    'def _ex_state(ex, state):\n'
    '    pos, inv = state["pos"], state["inv"]\n'
    '    ex["have_state"] = True\n'
    '    for k in range(3):\n'
    '        if pos[k] is not None:\n'
    '            key = str(pos[k][0]) + "," + str(pos[k][1])\n'
    '            ex["cells"][key] = ex["cells"].get(key, 0) + 1\n'
    '    ex["states"].add(hash(tuple((tuple(pos[k]) if pos[k] is not None else None, tuple(inv[k]) if inv[k] is not None else None) for k in range(3))))\n'
    '    held = [v for v in inv if v is not None]\n'
    '    if held:\n'
    '        best = [max(v[i] for v in held) for i in range(7)]\n'
    '        marks = {name: best[i] > 0 for i, name in enumerate(EX_ITEMS)}\n'
    '        marks.update({"pick1": best[5] >= 1, "pick2": best[5] >= 2, "pick3": best[5] >= 3, "sword1": best[6] >= 1})\n'
    '        for name, yes in marks.items():\n'
    '            if yes and name not in ex["first_items"]:\n'
    '                ex["first_items"][name] = ex["steps"]\n'
    '\n'
    '\n'
    'def _ex_track(manager, gid, r, answers):\n'
    '    ex = manager._ex[gid]\n'
    '    ex["steps"] += 1\n'
    '    if answers is not None:\n'
    '        lines = []\n'
    '        for k in range(3):\n'
    '            line = _ex_first_line(answers[k])\n'
    '            lines.append(line)\n'
    '            ex["answers"] += 1\n'
    '            ex["counts"][line] = ex["counts"].get(line, 0) + 1\n'
    '            if ex["last"][k] is not None and ex["last"][k] == line:\n'
    '                ex["repeat"] += 1\n'
    '            ex["last"][k] = line\n'
    '            if _ex_has_say(answers[k]):\n'
    '                ex["say"] += 1\n'
    '        import zlib\n'
    '        ex["seq"].append("%08x" % (zlib.crc32("|".join(lines).encode("utf-8")) & 0xffffffff))\n'
    '    try:\n'
    '        ex["invalid"] += sum(1 for k in range(3) if not bool(r["valid"][k]))\n'
    '    except Exception:\n'
    '        pass\n'
    '    chain = r.get("chain") or [k < r["stages"] for k in range(len(STAGE_NAMES))]\n'
    '    for k, x in enumerate(chain):\n'
    '        if bool(x) and ex["first"][k] < 0:\n'
    '            ex["first"][k] = ex["steps"]\n'
    '    texts = r.get("texts")\n'
    '    if texts and not r.get("done"):\n'
    '        _ex_obs(ex, texts)\n'
    '    if r.get("state"):\n'
    '        _ex_state(ex, r["state"])\n'
    '\n'
    '\n'
) + HELPER_ANCHOR

RESET_ANCHOR = "        texts = [None] * n\n        for gid, r in first.items():\n"
RESET_ADDED = (
    '        self._ex = {gid: _ex_new(len(STAGE_NAMES)) for gid in range(self.envs.games)}  # ' + MARK + ' exploration tracking\n'
    '        for gid, r in first.items():\n'
    '            try:\n'
    '                _ex_obs(self._ex[gid], r["texts"])\n'
    '                if r.get("state"):\n'
    '                    _ex_state(self._ex[gid], r["state"])\n'
    '            except Exception:\n'
    '                pass\n'
)

STEP_ANCHOR = '            self.game_return[gid] += r["reward"]\n'
STEP_ADDED = (
    '            try:\n'
    '                _ex_track(self, gid, r, by_game.get(gid))  # ' + MARK + '\n'
    '            except Exception:\n'
    '                pass\n'
)

END_ANCHOR = "        return out\n\n    def build_text_obs"
END_ADDED = (
    '        ex_file = os.environ.get("CRAFTAX_EXPLORE_FILE")  # ' + MARK + ' one line per game with the exploration measures\n'
    '        if ex_file and B == self.envs.N and hasattr(self, "_ex"):\n'
    '            try:\n'
    '                import csv, json, math\n'
    '                upd = int(os.environ.get("CRAFTAX_SKIP_UPDATES") or 0) + _ROLLOUTS["train"]\n'
    '                new_e = not os.path.exists(ex_file)\n'
    '                with open(ex_file, "a", encoding="utf-8", newline="") as fe:\n'
    '                    w = csv.writer(fe)\n'
    '                    if new_e:\n'
    '                        w.writerow(["tag", "update", "game", "map_slot", "map_seed", "n_steps", "n_answers", "n_say", "action_entropy", "n_distinct_actions", "repeat_rate", "invalid_rate",\n'
    '                                    "n_distinct_obs", "unchanged_obs_rate", "n_cells", "cell_entropy", "n_states", "n_item_types"] + [f"first_step_stage{k + 1}" for k in range(len(STAGE_NAMES))]\n'
    '                                   + ["first_items", "joint_seq", "action_counts", "cell_counts"])\n'
    '                    for g in range(self.envs.games):\n'
    '                        ex = self._ex[g]\n'
    '                        tot = max(1, ex["answers"])\n'
    '                        ent = -sum((c / tot) * math.log(c / tot) for c in ex["counts"].values()) if ex["answers"] else 0.0\n'
    '                        nobs = len(ex["obs"][0] | ex["obs"][1] | ex["obs"][2])\n'
    '                        visits = sum(ex["cells"].values())\n'
    '                        cent = -sum((c / visits) * math.log(c / visits) for c in ex["cells"].values()) if visits else ""\n'
    '                        have = ex["have_state"]\n'
    '                        w.writerow([self.tag, upd, g, g // max(1, int(self.envs.G)), getattr(self.envs, "map_seeds", [""] * self.envs.games)[g], ex["steps"], ex["answers"], ex["say"],\n'
    '                                    round(ent, 6), len(ex["counts"]), round(ex["repeat"] / tot, 6), round(ex["invalid"] / tot, 6), nobs,\n'
    '                                    round(ex["unchanged"] / max(1, ex["obs_steps"]), 6),\n'
    '                                    len(ex["cells"]) if have else "", round(cent, 6) if cent != "" else "", len(ex["states"]) if have else "",\n'
    '                                    sum(1 for n in EX_ITEMS if n in ex["first_items"]) if have else ""] + list(ex["first"])\n'
    '                                   + [json.dumps(ex["first_items"], sort_keys=True), " ".join(ex["seq"]), json.dumps(ex["counts"], sort_keys=True), json.dumps(ex["cells"], sort_keys=True)])\n'
    '            except Exception:\n'
    '                pass\n'
)


def patch_manager_text(text):
    """Returns the text of manager.py with the exploration file added. Stops when an anchor is not found exactly once (another version of manager.py)."""
    for name, a in (("class line", HELPER_ANCHOR), ("reset", RESET_ANCHOR), ("step", STEP_ANCHOR), ("end of success_evaluator", END_ANCHOR)):
        n = text.count(a)
        assert n == 1, f"FAILED the anchor {name} was found {n} times in manager.py, expected 1"
    new = text.replace(HELPER_ANCHOR, HELPER)
    new = new.replace(RESET_ANCHOR, RESET_ADDED + RESET_ANCHOR)
    new = new.replace(STEP_ANCHOR, STEP_ANCHOR + STEP_ADDED)
    new = new.replace(END_ANCHOR, END_ADDED + END_ANCHOR)
    compile(new, "manager.py", "exec")
    return new
