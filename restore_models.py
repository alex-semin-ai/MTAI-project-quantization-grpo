"""Puts the checkpoints of a Kaggle commit back, byte for byte, from the parts models_<tag>_partNN.zip made by pack_outputs.py.
Usage  python restore_models.py PARTS_FOLDER OUT_FOLDER
  PARTS_FOLDER  the folder with all models_<tag>_partNN.zip of one tag (download them all, keep the names)
  OUT_FOLDER    where to put the files. The result is OUT_FOLDER/<root name>/<run name>/global_step_N/... (the root name is ckpt), the same tree as /kaggle/working/ckpt.
The program reads MANIFEST.json inside the parts, writes every file (joins the chunks of a large file), and checks the size and the sha256 of every file against the manifest.
It stops with an error when a part is missing or a hash differs. It never overwrites a file that exists, it stops instead. Needs only Python 3, no other package."""
import glob
import hashlib
import json
import os
import sys
import zipfile

MB = 1024 * 1024


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * MB)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main(parts_dir, out_dir):
    zips = sorted(glob.glob(os.path.join(parts_dir, "models_*_part*.zip")))
    if not zips:
        raise SystemExit("FAILED no models_*_partNN.zip in " + parts_dir)
    with zipfile.ZipFile(zips[0]) as z:
        man = json.loads(z.read("MANIFEST.json"))
    have = {os.path.basename(p) for p in zips}
    missing = [n for n in man["part_names"] if n not in have]
    if missing:
        raise SystemExit("FAILED parts are missing " + str(missing) + ". The tag is " + man["tag"] + ", it has " + str(man["n_parts"]) + " parts.")
    root = os.path.join(out_dir, man["root_name"])
    zf = {n: zipfile.ZipFile(os.path.join(parts_dir, n)) for n in man["part_names"]}
    bad = []
    try:
        for rel, info in sorted(man["files"].items()):
            dest = os.path.join(root, *rel.split("/"))
            if os.path.exists(dest):
                raise SystemExit("FAILED " + dest + " exists, nothing is overwritten. Choose an empty OUT_FOLDER.")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as out:
                if info["chunks"]:
                    for ch in sorted(info["chunks"], key=lambda c: c["entry"]):
                        with zf[ch["part"]].open(ch["entry"]) as src:
                            while True:
                                b = src.read(8 * MB)
                                if not b:
                                    break
                                out.write(b)
                else:
                    with zf[info["part"]].open(rel) as src:
                        while True:
                            b = src.read(8 * MB)
                            if not b:
                                break
                            out.write(b)
            if os.path.getsize(dest) != info["size"] or sha256_file(dest) != info["sha256"]:
                bad.append(rel)
    finally:
        for z in zf.values():
            z.close()
    if bad:
        raise SystemExit("FAILED size or sha256 differ for " + str(bad[:10]) + (" ..." if len(bad) > 10 else ""))
    print(f"restored {len(man['files'])} files into {root}, every size and sha256 matches the manifest of tag {man['tag']}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
