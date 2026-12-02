#!/usr/bin/env python
"""Find the manifest(s) in whatever layout the inputs arrive in, and pool them.

  python scripts/prepare_inputs.py <inputs path> <out dir>        prints the manifest to run on
  python scripts/prepare_inputs.py --split <out dir>              per-team copies of pooled score CSVs
  python scripts/prepare_inputs.py --answers <answers path> <out dir>
                                                                  prints --set team=dir arguments

Accepted layouts (the PS does not fix the release layout; the mid-term test_set.zip was
test_set/part4/inputs/{manifest.csv,audio/,reference/} + test_set/part4/answers/):
  1. a manifest file                  .../manifest.csv
  2. one set, at any depth            <dir>/[test_set/][part4/][inputs/]manifest.csv
  3. pooled, one folder per team      <dir>/<team_id>/[part4/][inputs/]manifest.csv
                                      <dir>/[part4/]<team_id>/[inputs/]manifest.csv   (any such nesting)
The team id is the folder name that is not a structural name (inputs, part4, test_set, ...).
In layout 3 the manifests are merged into <out>/pooled_manifest.csv with clip_id = team_id/item_id
(Appendix A's pooled ID; IDs that already contain the team prefix are kept) and absolute audio paths,
so the models load once for all teams. Afterwards --split writes <out>/per_team/<team_id>/scores_*.csv
with each team's original clip IDs, so the outputs fit either expected format.
"""
import glob
import json
import os
import sys

import pandas as pd

# Folder names that describe structure, not a team (mid-term test_set.zip: test_set/part4/inputs/manifest.csv)
STRUCTURE = {"inputs", "input", "part4", "part-4", "part_4", "part 4", "test_set", "test-set", "testset",
             "pooled", "pooled_inputs", "release", "track1", "track_1", "track-1", "data"}
SKIP = {"answers", "answer", "__macosx", ".git", "results", "outputs"}


def _scan(root, filename, max_depth=5):
    """All <filename> files under root (no answers/ folders unless looking for answers), shallow first."""
    found = []
    root = os.path.abspath(root)
    for d, subdirs, files in os.walk(root):
        depth = os.path.relpath(d, root).count(os.sep) + (0 if d == root else 1)
        subdirs[:] = sorted(x for x in subdirs if not x.startswith(".") and
                            (filename != "manifest.csv" or x.lower() not in SKIP) and x.lower() != "__macosx")
        if depth >= max_depth:
            subdirs[:] = []
        if filename in files:
            found.append(os.path.join(d, filename))
    return found


def _team_of(path, root):
    """The team id = the path components between root and the file that are not structural names."""
    rel = os.path.relpath(os.path.dirname(path), os.path.abspath(root))
    parts = [x for x in ([] if rel == "." else rel.split(os.sep))
             if x.lower() not in STRUCTURE and x.lower() not in SKIP]
    return "/".join(parts)


def find(path):
    """-> ("single", manifest) or ("pooled", {team_id: manifest})."""
    if os.path.isfile(path):
        return "single", path
    if not os.path.isdir(path):
        sys.exit(f"error: {path} does not exist")
    found = _scan(path, "manifest.csv")
    if not found:
        sys.exit(f"error: no manifest.csv under {path}")
    if len(found) == 1:
        return "single", found[0]
    teams = {}
    for m in found:
        t = _team_of(m, path)
        if not t:
            sys.exit(f"error: several manifests but {m} sits in no team folder; give that manifest file directly")
        if t in teams:
            sys.exit(f"error: two manifests for team '{t}': {teams[t]} and {m}")
        teams[t] = m
    bad = [t for t in teams if not all(ch.isalnum() or ch in "._-/" for ch in t)]
    if bad:
        print(f"warning: team ids with unusual characters: {bad}", file=sys.stderr)
    return "pooled", dict(sorted(teams.items()))


def read(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d.columns = [c.strip().lower() for c in d.columns]
    return d


def absolute(p, base):
    p = str(p).strip()
    if not p:
        return p
    if os.path.isabs(p):
        return p
    for b in (base, os.path.dirname(base)):  # relative to the manifest folder, or to the set folder above inputs/
        q = os.path.join(b, p)
        if os.path.exists(q):
            return os.path.abspath(q)
    return os.path.abspath(os.path.join(base, p))


def pool(teams, out):
    parts, mapping = [], {}
    for t, m in teams.items():
        d = read(m)
        base = os.path.dirname(os.path.abspath(m))
        for c in ("audio_path", "reference_audio_path"):
            if c in d:
                d[c] = [absolute(p, base) for p in d[c]]
        local = [c[len(t) + 1:] if c.startswith(t + "/") else c for c in d["clip_id"]]
        d["clip_id"] = [f"{t}/{c}" for c in local]
        mapping[t] = {"manifest": os.path.abspath(m), "clips": len(d)}
        parts.append(d)
    pooled = pd.concat(parts, ignore_index=True)
    if pooled["clip_id"].duplicated().any():
        sys.exit("error: duplicate pooled clip IDs after merging")
    os.makedirs(out, exist_ok=True)
    pm = os.path.join(out, "pooled_manifest.csv")
    pooled.to_csv(pm, index=False, encoding="utf-8")
    json.dump({"layout": "pooled", "teams": mapping, "manifest": pm}, open(os.path.join(out, "inputs_layout.json"), "w"),
              indent=1)
    print(f"pooled {len(teams)} team folders, {len(pooled)} clips -> {pm}", file=sys.stderr)
    return pm


def split(out):
    lay = os.path.join(out, "inputs_layout.json")
    if not os.path.exists(lay):
        return
    teams = json.load(open(lay))["teams"]
    for f in sorted(glob.glob(os.path.join(out, "scores_*.csv"))):
        s = pd.read_csv(f, dtype=str, keep_default_na=False)
        for t in teams:
            part = s[s["clip_id"].str.startswith(t + "/")].copy()
            part["clip_id"] = part["clip_id"].str[len(t) + 1:]
            d = os.path.join(out, "per_team", t)
            os.makedirs(d, exist_ok=True)
            part.to_csv(os.path.join(d, os.path.basename(f)), index=False, encoding="utf-8")
    print(f"per-team copies in {os.path.join(out, 'per_team')}/<team_id>/", file=sys.stderr)


def answers(path, out):
    """--set arguments for score_part4.py: one answers folder, or one per team (any depth)."""
    found = _scan(path, "ratings.csv")
    if not found:
        sys.exit(f"error: no ratings.csv found under {path}")
    lay = os.path.join(out, "inputs_layout.json")
    pooled_teams = list(json.load(open(lay))["teams"]) if os.path.exists(lay) else []
    sets = {}
    for r in found:
        t = _team_of(r, path) if len(found) > 1 else (pooled_teams[0] if len(pooled_teams) == 1 else "local")
        if not t:
            sys.exit(f"error: several answers folders but {r} sits in no team folder")
        sets[t] = os.path.dirname(os.path.abspath(r))
    if pooled_teams:
        unknown = [t for t in sets if t not in pooled_teams]
        if unknown:
            print(f"warning: answers for teams not in the inputs: {unknown}", file=sys.stderr)
    return [f"--set={t}={d}" for t, d in sorted(sets.items())]


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--split":
        split(a[1])
    elif a and a[0] == "--answers":
        print("\n".join(answers(a[1], a[2])))
    else:
        kind, found = find(a[0])
        if kind == "single":
            print(os.path.abspath(found))
        else:
            print(pool(found, a[1]))
