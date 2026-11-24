"""Adds a per-game results file to craftax_verl/manager.py, for the analysis of step 6 (intervals over the 15 validation maps need the outcome of every game).
The classic manager writes one line per rollout (stats.csv). This patch also writes one line per game to the file named by the environment variable CRAFTAX_GAMES_FILE,
and does nothing when the variable is not set. The patch is applied to the text of manager.py while the fast notebook is built (make_fast_notebook.py), the file of the classic folder is never changed.
Columns  tag, update, game, map_slot, map_seed, stages, won, team_return, steps
  game      index of the game inside the rollout
  map_seed  the seed of the map the game was played on (self.envs.map_seeds, set at every reset)
  map_slot  game // games_per_map. The validation environment does not shuffle, so the map of a slot is seed_list[map_slot % number of maps], the same map in every validation.
"""
MARK = "[craftax fast patch]"

ANCHOR = (
    '            with open(stats, "a", encoding="utf-8") as f:\n'
    '                if new:\n'
    '                    f.write(STATS_HEADER + chr(10))\n'
    '                f.write(",".join(str(x) for x in row) + chr(10))\n'
    '        return out\n'
)

ADDED = (
    '        games_file = os.environ.get("CRAFTAX_GAMES_FILE")  # ' + MARK + ' one line per game, for the analysis per map\n'
    '        if games_file and B == self.envs.N:\n'
    '            try:\n'
    '                upd = int(os.environ.get("CRAFTAX_SKIP_UPDATES") or 0) + _ROLLOUTS["train"]\n'
    '                new_g = not os.path.exists(games_file)\n'
    '                with open(games_file, "a", encoding="utf-8") as fg:\n'
    '                    if new_g:\n'
    '                        fg.write("tag,update,game,map_slot,map_seed,stages,won,team_return,steps" + chr(10))\n'
    '                    for g in range(self.envs.games):\n'
    '                        fg.write(",".join(str(x) for x in (self.tag, upd, g, g // max(1, int(self.envs.G)), getattr(self.envs, "map_seeds", [""] * self.envs.games)[g], int(self.final[g]["stages"]), int(bool(self.final[g]["won"])),\n'
    '                                                           float(self.game_return[g]), int(self.final[g]["steps"]))) + chr(10))\n'
    '            except Exception:\n'
    '                pass\n'
)


def patch_manager_text(text):
    """Returns the text of manager.py with the per-game file added. Stops when the anchor is not found exactly once (another version of manager.py)."""
    n = text.count(ANCHOR)
    assert n == 1, f"FAILED the end of success_evaluator was found {n} times in manager.py, expected 1"
    new = text.replace(ANCHOR, ANCHOR[: -len("        return out\n")] + ADDED + "        return out\n")
    compile(new, "manager.py", "exec")
    return new
