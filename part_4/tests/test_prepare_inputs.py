#!/usr/bin/env python
"""Checks that every plausible Part 4 release layout is found and pooled correctly.

  python tests/test_prepare_inputs.py
"""
import csv
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import prepare_inputs as P  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        fails.append(name)


def make_set(d, ids, with_answers=True, prefixed_team=None):
    """The mid-term test_set.zip part4 layout: inputs/{manifest.csv,audio/,reference/}, answers/."""
    inp = os.path.join(d, "inputs")
    os.makedirs(os.path.join(inp, "audio"), exist_ok=True)
    os.makedirs(os.path.join(inp, "reference"), exist_ok=True)
    open(os.path.join(inp, "reference", "ref.wav"), "wb").write(b"RIFF")
    with open(os.path.join(inp, "manifest.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"])
        for c in ids:
            open(os.path.join(inp, "audio", f"{c}.wav"), "wb").write(b"RIFF")
            cid = f"{prefixed_team}/{c}" if prefixed_team else c
            w.writerow([cid, f"audio/{c}.wav", "Hindi", "x", "reference/ref.wav", "", ""])
    if with_answers:
        a = os.path.join(d, "answers")
        os.makedirs(a, exist_ok=True)
        for fn, head in (("clip_metadata.csv", "clip_id,system_id,text_id"),
                         ("ratings.csv", "clip_id,criterion,rater_id,rating"),
                         ("heard_words.csv", "clip_id,rater_id,heard_word")):
            open(os.path.join(a, fn), "w").write(head + "\n")


def run(args):
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "prepare_inputs.py")] + args,
                       capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


with tempfile.TemporaryDirectory() as t:
    # 1. our own mid-term test_set.zip, unzipped: test_set/part4/{inputs,answers}
    make_set(os.path.join(t, "L1", "test_set", "part4"), ["hi_a_001", "hi_b_001"])
    k, m = P.find(os.path.join(t, "L1"))
    check("mid-term layout test_set/part4/inputs/manifest.csv -> one set", k == "single" and m.endswith(
        os.path.join("test_set", "part4", "inputs", "manifest.csv")), m)
    check("answers/ folders are never taken as inputs", "answers" not in m)

    # 2. pooled: <team>/part4/inputs/manifest.csv (each team's test_set.zip unzipped under its team id)
    for team in ("team01", "team-02", "team.03"):
        make_set(os.path.join(t, "L2", team, "test_set", "part4"), ["hi_a_001", "ta_b_001"])
    k, teams = P.find(os.path.join(t, "L2"))
    check("pooled <team>/test_set/part4/inputs -> 3 teams", k == "pooled" and list(teams) == ["team-02", "team.03", "team01"],
          str(list(teams) if k == "pooled" else teams))

    # 3. pooled: part4/<team>/inputs/manifest.csv
    for team in ("teamA", "teamB"):
        make_set(os.path.join(t, "L3", "part4", team), ["hi_a_001"])
    k, teams = P.find(os.path.join(t, "L3"))
    check("pooled part4/<team>/inputs -> 2 teams", k == "pooled" and list(teams) == ["teamA", "teamB"], str(teams))

    # 4. pooled: <team>/manifest.csv (flat), IDs already prefixed for one team
    make_set(os.path.join(t, "L4", "teamA"), ["hi_a_001"])
    make_set(os.path.join(t, "L4", "teamB"), ["hi_a_001"], prefixed_team="teamB")
    k, teams = P.find(os.path.join(t, "L4"))
    out = os.path.join(t, "out4")
    pm = P.pool(teams, out)
    rows = list(csv.DictReader(open(pm, encoding="utf-8")))
    check("pooling gives team_id/item_id IDs without double prefixes",
          sorted(r["clip_id"] for r in rows) == ["teamA/hi_a_001", "teamB/hi_a_001"], str([r["clip_id"] for r in rows]))
    check("pooled audio and reference paths are absolute and exist",
          all(os.path.isabs(r["audio_path"]) and os.path.exists(r["audio_path"]) and os.path.exists(r["reference_audio_path"])
              for r in rows))
    code, sets, err = run(["--answers", os.path.join(t, "L4"), out])
    check("per-team answers folders -> one --set per team",
          code == 0 and sets.splitlines() == [f"--set=teamA={os.path.join(t, 'L4', 'teamA', 'answers')}",
                                              f"--set=teamB={os.path.join(t, 'L4', 'teamB', 'answers')}"], sets or err)

    # 5. one merged manifest file given directly
    k, m = P.find(os.path.join(t, "L1", "test_set", "part4", "inputs", "manifest.csv"))
    check("a manifest file given directly -> one set", k == "single")

    # 6. single set: answers path -> --set=local=...
    code, sets, err = run(["--answers", os.path.join(t, "L1"), os.path.join(t, "out1")])
    check("single answers folder -> --set=local=...", code == 0 and sets.startswith("--set=local="), sets or err)

    # 7. split writes per-team copies with local IDs
    with open(os.path.join(out, "scores_baseline.csv"), "w") as f:
        f.write("clip_id,criterion,score,predicted_word\nteamA/hi_a_001,naturalness,3.1,\nteamB/hi_a_001,naturalness,2.9,\n")
    P.split(out)
    a = open(os.path.join(out, "per_team", "teamA", "scores_baseline.csv")).read()
    check("--split writes per-team score files with the original clip IDs", "\nhi_a_001,naturalness,3.1," in a, a)

    # 8. nothing there
    os.makedirs(os.path.join(t, "empty"))
    code, _, err = run([os.path.join(t, "empty"), os.path.join(t, "o")])
    check("no manifest -> clear error, non-zero exit", code != 0 and "no manifest.csv" in err, err)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
