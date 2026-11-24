"""One-off helper, run once. Edits make_fast_notebook.py, cells/baseline_cell_fast.py and cells/final_validation_cell.py so that the notebook writes games.csv (see manager_games.py)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def edit(path, pairs):
    p = HERE / path
    s = p.read_text(encoding="utf-8")
    for a, b in pairs:
        assert s.count(a) == 1, (path, a[:70], s.count(a))
        s = s.replace(a, b)
    p.write_text(s, encoding="utf-8")


edit("make_fast_notebook.py", [
    ("import json\nimport re\nimport sys\nfrom pathlib import Path\n",
     "import ast\nimport json\nimport re\nimport sys\nfrom pathlib import Path\n\nsys.path.insert(0, str(Path(__file__).resolve().parent))\nfrom manager_games import patch_manager_text  # noqa: E402\n"),
    ("\n\ndef build():\n",
     '''

def patch_files_entry(c4, key, fn):
    """cell 4 of the classic notebook is code with a dictionary FILES of file texts. Returns the code with the text of one file changed by fn (the literal is read, changed and written again)."""
    tree = ast.parse(c4)
    lines = c4.split("\\n")
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln.encode("utf-8")) + 1)
    raw = c4.encode("utf-8")
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == key:
                    a = offs[v.lineno - 1] + v.col_offset
                    b = offs[v.end_lineno - 1] + v.end_col_offset
                    new_text = fn(ast.literal_eval(v))
                    return (raw[:a] + repr(new_text).encode("utf-8") + raw[b:]).decode("utf-8")
    raise AssertionError("FAILED the key " + key + " is not in the FILES dictionary of cell 4")


def build():
'''),
    ("    c4 = text_of(cells[4])\n", "    c4 = patch_files_entry(text_of(cells[4]), \"craftax_verl/manager.py\", patch_manager_text)      # games.csv, one line per game\n"),
    ('QSAMPLER_LOGRHO_FILE=f"{RUN_DIR}/logrho_hist.jsonl", QSAMPLER_ARCHIVE_DIR="")',
     'QSAMPLER_LOGRHO_FILE=f"{RUN_DIR}/logrho_hist.jsonl", QSAMPLER_ARCHIVE_DIR="", CRAFTAX_GAMES_FILE=f"{RUN_DIR}/games.csv")'),
])
edit("cells/baseline_cell_fast.py", [
    ('CRAFTAX_STATS_FILE=f"{BASE_DIR}/stats.csv",', 'CRAFTAX_STATS_FILE=f"{BASE_DIR}/stats.csv", CRAFTAX_GAMES_FILE=f"{BASE_DIR}/games.csv",'),
])
edit("cells/final_validation_cell.py", [
    ('CRAFTAX_STATS_FILE=f"{FINAL_DIR}/stats.csv",', 'CRAFTAX_STATS_FILE=f"{FINAL_DIR}/stats.csv", CRAFTAX_GAMES_FILE=f"{FINAL_DIR}/games.csv",'),
])
print("done")
