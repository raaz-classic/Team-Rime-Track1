#!/usr/bin/env python
"""Checks of the Part 4 scorer and the Appendix A protocol against known answers.

  python tests/test_score_part4.py        (prints PASS/FAIL per check; exit 1 on any failure)
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from part4.appendix_a import ci95, draws, pair_id, select  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        fails.append(name)


# --- Appendix A -------------------------------------------------------------------------------
check("Appendix A worked example: 123|bootstrap|facts_and_names|1|j, n=10 -> 0, 8, 1",
      draws(123, "facts_and_names", 1, 10)[:3] == [0, 8, 1], str(draws(123, "facts_and_names", 1, 10)[:3]))
check("seed written without leading zeros", draws("0123", "facts_and_names", 1, 10) == draws(123, "facts_and_names", 1, 10))
check("CI = zero-based positions 24 and 974 of 1,000 sorted differences",
      ci95(list(np.random.RandomState(0).permutation(1000).astype(float))) == [24.0, 974.0])
check("ranking pair ID: pooled clip IDs sorted in UTF-8 order and joined with ~",
      pair_id("t/b", "t/a") == "t/a~t/b")
check("selection is a pure function of seed|selection|item_id",
      select(7, "part2_items_hi", ["x", "y", "z", "w"], 2) == select(7, "part2_items_hi", ["w", "z", "y", "x"], 2))


# --- synthetic contributed sets with known answers ------------------------------------------------
def make_set(root, team, pooled, n_text=12, systems=("human", "sysA", "sysB")):
    """Listeners: rating = system quality (human 5, sysA 3/4, sysB 1/2) with +/-0 or 1 noise; the two
    listeners always within one point. Minimal-pair items: every clip; both listeners hear the target."""
    rows, rat, hw, meta = [], [], [], []
    qual = {"human": 5, "sysA": 3, "sysB": 1}
    for L, lang in (("hi", "Hindi"), ("ta", "Tamil")):
        for t in range(n_text):
            for s in systems:
                cid = f"{L}_{s}_{t:03d}"
                full = f"{team}/{cid}" if pooled else cid
                rows.append(dict(clip_id=full, audio_path=f"a/{cid}.wav", language=lang, text="x",
                                 reference_audio_path=f"ref_{L}.wav", target_word="T", contrast="C"))
                meta.append(dict(clip_id=cid, system_id=s, text_id=f"{L}{t}"))
                for crit in ("naturalness", "pronunciation", "speaker_similarity"):
                    q = qual[s] - (t % 2 if s != "human" else 0)
                    rat.append(dict(clip_id=cid, criterion=crit, rater_id="r1", rating=q))
                    rat.append(dict(clip_id=cid, criterion=crit, rater_id="r2", rating=max(1, q - (t % 3 == 0))))
                hw += [dict(clip_id=cid, rater_id="r1", heard_word="T"), dict(clip_id=cid, rater_id="r2", heard_word="T")]
    d = os.path.join(root, team)
    os.makedirs(d, exist_ok=True)
    pd.DataFrame(rat).to_csv(os.path.join(d, "ratings.csv"), index=False)
    pd.DataFrame(hw).to_csv(os.path.join(d, "heard_words.csv"), index=False)
    pd.DataFrame(meta).to_csv(os.path.join(d, "clip_metadata.csv"), index=False)
    return pd.DataFrame(rows), pd.DataFrame(rat)


def scores(man, rat, team_of, good, drop=None):
    """good=True: score = listeners mean rating; False: reversed; words right/wrong."""
    mean = rat.groupby(["clip_id", "criterion"])["rating"].mean()
    out = []
    for i, r in enumerate(man.itertuples()):
        loc = r.clip_id.split("/")[-1]
        for crit in ("naturalness", "pronunciation", "speaker_similarity"):
            v = mean[(loc, crit)]  # ties exactly where the listeners tie -> Spearman exactly 1
            out.append(dict(clip_id=r.clip_id, criterion=crit, score=v if good else -v,
                            predicted_word="T" if good else "C"))
    df = pd.DataFrame(out)
    if drop:
        df = df[df.clip_id != drop]
    return df


def run(tmp, man, sys_df, base_df, sets, extra=()):
    mp = os.path.join(tmp, "manifest.csv")
    man.to_csv(mp, index=False, encoding="utf-8-sig")  # with a BOM, like Excel exports
    sys_df.to_csv(os.path.join(tmp, "sys.csv"), index=False)
    base_df.to_csv(os.path.join(tmp, "base.csv"), index=False)
    out = os.path.join(tmp, "res.json")
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "score_part4.py"), "--seed", "42", "--system",
           os.path.join(tmp, "sys.csv"), "--baseline", os.path.join(tmp, "base.csv"), "--manifest", mp,
           "--out", out, "--min-clips", "20", "--min-items", "10"] + [f"--set={t}={os.path.join(tmp, t)}" for t in sets]
    p = subprocess.run(cmd + list(extra), capture_output=True, text=True)
    if p.returncode:
        print(p.stderr)
    return json.load(open(out))


with tempfile.TemporaryDirectory() as tmp:
    mA, rA = make_set(tmp, "teamA", pooled=True)
    mB, rB = make_set(tmp, "teamB", pooled=True)
    man = pd.concat([mA, mB], ignore_index=True)
    rat = pd.concat([rA, rB], ignore_index=True)
    res = run(tmp, man, scores(man, rat, None, True), scores(man, rat, None, False), ["teamA", "teamB"])
    M = res["measures"]
    check("pooled IDs + BOM manifest: every agreement set qualifies",
          all(v["qualifies"] for v in res["coverage"]["agreement"].values()), str(len(res["coverage"]["agreement"])))
    check("perfect system: agreement Spearman = 1.0", abs(M["agreement"]["system"] - 1) < 1e-9, f"{M['agreement']['system']:.4f}")
    check("reversed baseline: agreement Spearman = -1.0", abs(M["agreement"]["baseline"] + 1) < 1e-9)
    check("ceiling is the listener-vs-listener Spearman (0 < c < 1 here)", 0 < M["agreement"]["ceiling"] < 1,
          f"{M['agreement']['ceiling']:.3f}")
    check("agreement share capped at 1 when above the ceiling", M["agreement"]["share_system"] == 1.0)
    check("word identification: 1.0 vs 0.0", M["word_identification"]["system"] == 1.0
          and M["word_identification"]["baseline"] == 0.0)
    check("pairwise: 1.0 vs 0.0", M["pairwise_ranking"]["system"] == 1.0 and M["pairwise_ranking"]["baseline"] == 0.0)
    check("CI of x-b excludes zero for a clearly better system", M["agreement"]["diff_ci95"][0] > 0)
    check("end-term points: 3 + 1 + 1 = 5 for a perfect system", abs(res["points"]["system_endterm_absolute"] - 5) < 1e-9)
    check("output checks: no missing outputs", res["output_checks"]["part_works"])

    res2 = run(tmp, man, scores(man, rat, None, True), scores(man, rat, None, False), ["teamA", "teamB"],
               ["--exclude-team", "teamA"])
    check("--exclude-team drops the own set from every measure",
          all(not k.startswith("teamA") for k in res2["coverage"]["agreement"]) and res2["measures"]["agreement"]["system"] == 1.0)

    res3 = run(tmp, man, scores(man, rat, None, True, drop="teamA/hi_human_000"), scores(man, rat, None, False),
               ["teamA", "teamB"])
    check("a missing output is caught and the part scores 0 (PS: every part must work)",
          not res3["output_checks"]["part_works"] and res3["points"]["system_endterm_absolute"] == 0.0,
          f"missing={res3['output_checks']['system']['missing_outputs']}")

    os.remove(os.path.join(tmp, "teamA", "heard_words.csv")); os.remove(os.path.join(tmp, "teamB", "heard_words.csv"))
    res4 = run(tmp, man, scores(man, rat, None, True), scores(man, rat, None, False), ["teamA", "teamB"])
    check("no word-identification data: its point moves to agreement (weight 4)",
          res4["points"]["weights_used"]["agreement"] == 4.0 and "word_identification" not in res4["measures"])

    tied = scores(man, rat, None, True)
    tied.loc[tied.criterion == "naturalness", "score"] = 3.0
    res5 = run(tmp, man, tied, scores(man, rat, None, False), ["teamA", "teamB"])
    check("constant scores give correlation 0 (PS undefined-correlation rule)",
          abs(res5["measures"]["agreement"]["system_by_lang_criterion"]["hi/naturalness"]) < 1e-12)
    check("predicted ties count as wrong in pairwise ranking",
          res5["measures"]["pairwise_ranking"]["system_by_criterion"]["naturalness"] == 0.0)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
