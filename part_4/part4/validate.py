"""Check a score CSV against its manifest and the PS output contract."""
from __future__ import annotations

import math

import pandas as pd

from .fusion import CRITERIA
from .manifest import read_table


def check(scores: pd.DataFrame, manifest_path: str) -> list[str]:
    problems = []
    man = read_table(manifest_path)
    if list(scores.columns) != ["clip_id", "criterion", "score", "predicted_word"]:
        problems.append(f"columns are {list(scores.columns)}, expected clip_id,criterion,score,predicted_word")
        return problems
    ids = set(man["clip_id"])
    got = scores.groupby("clip_id")["criterion"].apply(list).to_dict()
    for cid in man["clip_id"]:
        crits = got.get(cid, [])
        if sorted(crits) != sorted(CRITERIA):
            problems.append(f"{cid}: criteria {crits}, expected one row each of {list(CRITERIA)}")
    extra = set(got) - ids
    if extra:
        problems.append(f"{len(extra)} clip_id(s) not in the manifest, e.g. {sorted(extra)[:3]}")
    for r in scores.itertuples():
        try:
            ok = math.isfinite(float(r.score))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            problems.append(f"{r.clip_id}/{r.criterion}: score '{r.score}' is not a finite number")
    mp = man.set_index("clip_id")
    pw = scores.groupby("clip_id")["predicted_word"].agg(lambda s: set(map(str, s)))
    for cid, words in pw.items():
        if cid not in mp.index:
            continue
        t, c = mp.at[cid, "target_word"], mp.at[cid, "contrast"]
        if t and c:
            allowed = {t, c, "unclear"}
            if len(words) != 1 or not words <= allowed:
                problems.append(f"{cid}: predicted_word {words} not one of {allowed}")
        elif words - {"", "nan"}:
            problems.append(f"{cid}: predicted_word {words} on a non-minimal-pair clip")
    return problems


def constant_scores(scores: pd.DataFrame, manifest_path: str) -> list[str]:
    """Warn when a criterion has one score for every clip of a language (Spearman would be 0)."""
    man = read_table(manifest_path).set_index("clip_id")
    lang = man["language"].str.lower().str[:2]
    out = []
    for crit, g in scores.groupby("criterion"):
        g = g.set_index("clip_id")
        for L, ids in lang.groupby(lang).groups.items():
            v = g.loc[g.index.intersection(ids), "score"].round(4)
            if len(v) > 2 and v.nunique() == 1:
                out.append(f"{crit}/{L}: every clip has the same score")
    return out
