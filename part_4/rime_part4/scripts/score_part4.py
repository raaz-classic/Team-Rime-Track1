#!/usr/bin/env python
"""Part 4 scorer: PS "How Part 4 is evaluated" + Appendix A bootstrap + end-term points.

  python scripts/score_part4.py --seed <released seed> \
      --system outputs/part4_system_scores.csv --baseline outputs/part4_baseline_scores.csv \
      --manifest <pooled inputs>/manifest.csv \
      --set teamA=<answers dir> --set teamB=<answers dir> ... \
      --exclude-team <our team_id> \
      --out evaluation/part4_results.json

Each answers dir holds ratings.csv (clip_id, criterion, rater_id, rating 1-5),
heard_words.csv (clip_id, rater_id, heard_word) and clip_metadata.csv
(clip_id, system_id, text_id). Clip IDs may be local ("hi_001") or pooled
("teamA/hi_001") in any file; items are always identified as team_id/item_id.

Measures (PS):
  agreement      Spearman(score, listeners' average rating) per contributed set x criterion
                 x language, on clips whose two ratings differ by <= 1; a set counts with >= 30
                 such clips, each listener's ratings varying and the average varying. Average
                 over sets per criterion-language, then over the six combinations. Ceiling =
                 Spearman between the two listeners, averaged the same way. A constant vector
                 gives correlation 0 (also inside every bootstrap replicate).
  word id        accuracy of predicted_word on minimal-pair items where both listeners gave the
                 same label (unclear included); a set-language counts with >= 10 such items.
  pairwise       naturalness and speaker_similarity: pairs with the same text_id and language,
                 different system_id, a strict same-direction preference from both listeners
                 (speaker pairs also share the reference); >= 10 pairs per set-criterion-language;
                 each pair counted once; a predicted tie is wrong; average the two criteria.
Bootstrap (Appendix A): 1,000 paired replicates keyed part4_agreement/<team>/<lang>/<criterion>,
part4_word_identification, part4_pairwise_ranking/<criterion>; CI of x - b at positions 24/974.
Points: end-term guidelines (absolute: weight x share, agreement share = x / ceiling) and, for
reference, the PS level rule (CI and gap closed g). Fallbacks for unavailable measures as in the PS.
"""
import argparse
import hashlib
import json
import os
import sys
import unicodedata

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part4.appendix_a import REPLICATES, ci95, draws, pair_id, seed_text, utf8_key, utf8_sorted  # noqa: E402

CRITS = ("naturalness", "pronunciation", "speaker_similarity")
PAIR_CRITS = ("naturalness", "speaker_similarity")
WEIGHTS = {"agreement": 3.0, "word_identification": 1.0, "pairwise_ranking": 1.0}
PS_MIN = {"agree": 30, "words": 10, "pairs": 10}
MIN = dict(PS_MIN)
LANGS = {"hindi": "hi", "hi": "hi", "hin": "hi", "tamil": "ta", "ta": "ta", "tam": "ta"}


def nfc(s):
    return unicodedata.normalize("NFC", str(s).strip())


def local_id(cid, team):
    cid = str(cid).strip()
    return cid[len(team) + 1:] if cid.startswith(team + "/") else cid


def read_csv(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d.columns = [c.strip().lower() for c in d.columns]
    return d


def spear(a, b):
    """Spearman with the PS undefined-correlation rule: a constant vector gives 0."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return 0.0
    r = spearmanr(a, b).correlation
    return float(r) if np.isfinite(r) else 0.0


def two_listeners(rows):
    """{rater_id: rating} -> the two listeners' (rater_id, rating), in UTF-8 rater_id order."""
    ids = utf8_sorted(rows)[:2]
    return [(i, rows[i]) for i in ids]


# ----------------------------------------------------------------------------- eligible items
def build(sets, manifest, exclude):
    man = read_csv(manifest)
    man_ids = set(man["clip_id"])
    agree, words, pairs, coverage, notes = {}, [], {}, {"agreement": {}, "word_identification": {},
                                                         "pairwise_ranking": {}}, []
    for team, d in sets:
        if team in exclude:
            notes.append(f"set {team} excluded (own set)")
            continue
        meta = read_csv(os.path.join(d, "clip_metadata.csv"))
        meta["local"] = [local_id(c, team) for c in meta["clip_id"]]
        sysid = dict(zip(meta["local"], meta["system_id"]))
        tid = dict(zip(meta["local"], meta["text_id"]))
        # manifest rows of this set (pooled "team/id" or local "id")
        rows = {}
        for r in man.itertuples():
            loc = local_id(r.clip_id, team)
            if loc in sysid and (r.clip_id == f"{team}/{loc}" or r.clip_id == loc):
                rows[loc] = r
        missing = [c for c in sysid if c not in rows]
        if missing:
            notes.append(f"set {team}: {len(missing)} metadata clips not in the manifest (ignored)")
        lang = {c: LANGS.get(str(r.language).strip().lower()) for c, r in rows.items()}
        ref = {c: str(r.reference_audio_path).strip() for c, r in rows.items()}
        is_mp = {c: bool(str(r.target_word).strip() and str(r.contrast).strip()) for c, r in rows.items()}
        pid = {c: (f"{team}/{c}" if f"{team}/{c}" in man_ids else c) for c in rows}  # ID as in the score files
        key = {c: f"{team}/{c}" for c in rows}  # Appendix A item ID

        rat = read_csv(os.path.join(d, "ratings.csv"))
        R = {}
        for r in rat.itertuples():
            c = local_id(r.clip_id, team)
            if c in rows and r.criterion.strip() in CRITS:
                R.setdefault((c, r.criterion.strip()), {})[r.rater_id.strip()] = float(r.rating)

        for crit in CRITS:
            for L in ("hi", "ta"):
                items = []
                for c in rows:
                    two = two_listeners(R.get((c, crit), {}))
                    if lang[c] == L and len(two) == 2 and abs(two[0][1] - two[1][1]) <= 1:
                        items.append((key[c], pid[c], two[0][1], two[1][1]))
                r1 = np.array([x[2] for x in items]); r2 = np.array([x[3] for x in items])
                ok = (len(items) >= MIN["agree"] and len(set(r1)) > 1 and len(set(r2)) > 1
                      and len(set(r1 + r2)) > 1)
                coverage["agreement"][f"{team}/{L}/{crit}"] = {"usable_clips": len(items), "qualifies": bool(ok)}
                if ok:
                    agree[(team, L, crit)] = sorted(items, key=lambda x: utf8_key(x[0]))

        hw_path = os.path.join(d, "heard_words.csv")
        HW = {}
        if os.path.exists(hw_path):
            for r in read_csv(hw_path).itertuples():
                c = local_id(r.clip_id, team)
                if c in rows and is_mp[c]:
                    HW.setdefault(c, {})[r.rater_id.strip()] = nfc(r.heard_word)
        for L in ("hi", "ta"):
            agreed = []
            for c, h in HW.items():
                two = two_listeners(h)
                if lang[c] == L and len(two) == 2 and two[0][1] == two[1][1]:
                    agreed.append((key[c], pid[c], two[0][1]))
            ok = len(agreed) >= MIN["words"]
            coverage["word_identification"][f"{team}/{L}"] = {"agreed_items": len(agreed), "qualifies": ok}
            if ok:
                words.extend(agreed)

        for crit in PAIR_CRITS:
            for L in ("hi", "ta"):
                cl = utf8_sorted([c for c in rows if lang[c] == L and c in tid and len(R.get((c, crit), {})) >= 2])
                ps = []
                for i in range(len(cl)):
                    for j in range(i + 1, len(cl)):
                        a, b = cl[i], cl[j]
                        if tid[a] != tid[b] or sysid[a] == sysid[b]:
                            continue
                        if crit == "speaker_similarity" and ref[a] != ref[b]:
                            continue
                        Ra, Rb = R[(a, crit)], R[(b, crit)]
                        common = utf8_sorted(set(Ra) & set(Rb))
                        if len(common) >= 2:  # the same two listeners rated both clips
                            prefs = [Ra[x] - Rb[x] for x in common[:2]]
                        else:  # different listeners: compare first with first, second with second
                            prefs = [p[1] - q[1] for p, q in zip(two_listeners(Ra), two_listeners(Rb))]
                        if len(prefs) < 2 or 0 in prefs or np.sign(prefs[0]) != np.sign(prefs[1]):
                            continue
                        hi_, lo_ = (pid[a], pid[b]) if prefs[0] > 0 else (pid[b], pid[a])
                        ps.append((pair_id(key[a], key[b]), hi_, lo_))
                ok = len(ps) >= MIN["pairs"]
                coverage["pairwise_ranking"][f"{team}/{L}/{crit}"] = {"usable_pairs": len(ps), "qualifies": ok}
                if ok:
                    pairs.setdefault(crit, []).extend(ps)
    for crit in pairs:
        uniq = {p[0]: p for p in pairs[crit]}  # count each pair once
        pairs[crit] = [uniq[k] for k in utf8_sorted(uniq)]
    words = sorted({w[0]: w for w in words}.values(), key=lambda x: utf8_key(x[0]))
    return agree, words, pairs, coverage, notes


# ----------------------------------------------------------------------------- outputs
def load_scores(path, manifest):
    s = read_csv(path)
    man = read_csv(manifest)
    score = {}
    for c, k, v in zip(s["clip_id"], s["criterion"], s["score"]):
        try:
            score[(c.strip(), k.strip())] = float(v)
        except ValueError:
            pass
    pw = {}
    for c, w in zip(s["clip_id"], s["predicted_word"]):
        pw.setdefault(c.strip(), nfc(w))
    # PS: a part works only if there is an output for every evaluation item
    missing, invalid = 0, 0
    for r in man.itertuples():
        for k in CRITS:
            v = score.get((r.clip_id, k))
            if v is None or not np.isfinite(v):
                missing += 1
        if str(r.target_word).strip() and str(r.contrast).strip():
            w = pw.get(r.clip_id, "")
            if not w:
                missing += 1
            elif w not in (nfc(r.target_word), nfc(r.contrast), "unclear"):
                invalid += 1
    return score, pw, {"missing_outputs": missing, "invalid_predicted_word": invalid}


def agreement_value(agree, score, sel=None):
    by = {}
    for k, items in agree.items():
        it = items if sel is None else [items[i] for i in sel[k]]
        s = [score.get((p, k[2]), np.nan) for _, p, _, _ in it]
        s = [-1e9 if not np.isfinite(v) else v for v in s]  # missing output ranks last (and is reported)
        by.setdefault((k[1], k[2]), []).append(spear(s, [a + b for _, _, a, b in it]))
    return float(np.mean([np.mean(v) for v in by.values()])), {f"{L}/{c}": float(np.mean(v)) for (L, c), v in by.items()}


def ceiling_value(agree):
    by = {}
    for k, items in agree.items():
        by.setdefault((k[1], k[2]), []).append(spear([a for *_, a, _ in items], [b for *_, b in items]))
    return float(np.mean([np.mean(v) for v in by.values()])), {f"{L}/{c}": float(np.mean(v)) for (L, c), v in by.items()}


def wordid_value(words, pw, sel=None):
    it = words if sel is None else [words[i] for i in sel]
    return float(np.mean([pw.get(p, "") == w for _, p, w in it]))


def pairwise_value(pairs, score, sel=None):
    accs = {}
    for crit, ps in pairs.items():
        it = ps if sel is None else [ps[i] for i in sel[crit]]
        accs[crit] = float(np.mean([score.get((h, crit), np.nan) > score.get((l, crit), np.nan) for _, h, l in it]))
    return float(np.mean(list(accs.values()))), accs


# ----------------------------------------------------------------------------- points
def level(x, b, c, lo, hi, works):
    """PS level rule (higher is better)."""
    if not works or hi < 0:
        return 0
    if lo <= 0:
        return 1
    if c <= b:  # ceiling no better than the baseline
        return 2
    g = (x - b) / (c - b)
    return 2 if g < 0.25 else 3 if g < 0.5 else 4


def weights(available):
    """PS fallbacks: an unavailable word-id/pairwise measure moves its points to agreement; without
    agreement the 5 points are split equally among what remains; with nothing, 2.5 neutral points."""
    w = {k: (WEIGHTS[k] if available[k] else 0.0) for k in WEIGHTS}
    if available["agreement"]:
        w["agreement"] += sum(WEIGHTS[k] for k in WEIGHTS if k != "agreement" and not available[k])
    else:
        n = sum(available.values())
        w = {k: (5.0 / n if available[k] else 0.0) for k in WEIGHTS} if n else w
    return w


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--set", action="append", required=True, help="team_id=answers_dir (repeat per set)")
    ap.add_argument("--exclude-team", action="append", default=[], help="own team_id: not scored on its own set")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-clips", type=int, default=PS_MIN["agree"], help="local checks only; PS = 30")
    ap.add_argument("--min-items", type=int, default=PS_MIN["words"], help="local checks only; PS = 10")
    a = ap.parse_args()
    MIN.update(agree=a.min_clips, words=a.min_items, pairs=a.min_items)
    ps_thresholds = MIN == PS_MIN
    seed = seed_text(a.seed)
    sets = [s.split("=", 1) for s in a.set]

    agree, words, pairs, coverage, notes = build(sets, a.manifest, set(a.exclude_team))
    sx, wx, ox = load_scores(a.system, a.manifest)
    sb, wb, ob = load_scores(a.baseline, a.manifest)
    works = ox["missing_outputs"] == 0 and ob["missing_outputs"] == 0
    res = {"inputs": {"seed": int(seed), "replicates": REPLICATES, "ci_positions": [24, 974],
                      "system_sha256": sha_file(a.system), "baseline_sha256": sha_file(a.baseline),
                      "manifest_sha256": sha_file(a.manifest), "sets": [t for t, _ in sets],
                      "excluded": a.exclude_team, "thresholds": MIN, "ps_thresholds": ps_thresholds},
           "output_checks": {"system": ox, "baseline": ob, "part_works": works},
           "coverage": coverage, "notes": notes}
    if not ps_thresholds:
        res["notes"].append("coverage thresholds lowered: local check only, not PS results")

    m = {}
    if agree:
        (x, xb), (b, bb), (c, cb) = agreement_value(agree, sx), agreement_value(agree, sb), ceiling_value(agree)
        diffs = []
        for r in range(1, REPLICATES + 1):
            sel = {k: draws(seed, f"part4_agreement/{k[0]}/{k[1]}/{k[2]}", r, len(v)) for k, v in agree.items()}
            diffs.append(agreement_value(agree, sx, sel)[0] - agreement_value(agree, sb, sel)[0])
        m["agreement"] = {"system": x, "baseline": b, "ceiling": c, "system_by_lang_criterion": xb,
                          "baseline_by_lang_criterion": bb, "ceiling_by_lang_criterion": cb,
                          "diff_ci95": ci95(diffs), "share_system": float(np.clip(x / c, 0, 1)) if c > 0 else 0.0,
                          "share_baseline": float(np.clip(b / c, 0, 1)) if c > 0 else 0.0}
    if words:
        x, b = wordid_value(words, wx), wordid_value(words, wb)
        diffs = []
        for r in range(1, REPLICATES + 1):
            sel = draws(seed, "part4_word_identification", r, len(words))
            diffs.append(wordid_value(words, wx, sel) - wordid_value(words, wb, sel))
        m["word_identification"] = {"system": x, "baseline": b, "ceiling": 1.0, "items": len(words),
                                    "diff_ci95": ci95(diffs), "share_system": x, "share_baseline": b}
    if pairs:
        (x, xc), (b, bc) = pairwise_value(pairs, sx), pairwise_value(pairs, sb)
        diffs = []
        for r in range(1, REPLICATES + 1):
            sel = {cr: draws(seed, f"part4_pairwise_ranking/{cr}", r, len(v)) for cr, v in pairs.items()}
            diffs.append(pairwise_value(pairs, sx, sel)[0] - pairwise_value(pairs, sb, sel)[0])
        m["pairwise_ranking"] = {"system": x, "baseline": b, "ceiling": 1.0, "system_by_criterion": xc,
                                 "baseline_by_criterion": bc, "pairs": {k: len(v) for k, v in pairs.items()},
                                 "diff_ci95": ci95(diffs), "share_system": x, "share_baseline": b}

    avail = {k: k in m for k in WEIGHTS}
    w = weights(avail)
    total_abs, total_abs_b, total_lvl = 0.0, 0.0, 0.0
    for k, v in m.items():
        v["weight"] = w[k]
        v["points_system"] = w[k] * v["share_system"] if works else 0.0  # end-term guidelines: absolute
        v["points_baseline"] = w[k] * v["share_baseline"]
        v["level_ps"] = level(v["system"], v["baseline"], v["ceiling"], *v["diff_ci95"], works)
        v["points_by_level_ps"] = w[k] * v["level_ps"] / 4
        total_abs += v["points_system"]; total_abs_b += v["points_baseline"]; total_lvl += v["points_by_level_ps"]
    if not any(avail.values()):
        total_abs = total_abs_b = total_lvl = 2.5
        res["notes"].append("no qualifying data for any measure: 2.5 neutral points (PS)")
    res["measures"] = m
    res["points"] = {"system_endterm_absolute": round(total_abs, 4), "baseline_endterm_absolute": round(total_abs_b, 4),
                     "system_ps_level_rule": round(total_lvl, 4), "out_of": 5.0, "weights_used": w}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"seed {seed}, {REPLICATES} replicates, CI positions 24/974, sets {[t for t, _ in sets]}"
          + (f", excluded {a.exclude_team}" if a.exclude_team else ""))
    print(f"outputs: system missing={ox['missing_outputs']} invalid={ox['invalid_predicted_word']}; "
          f"baseline missing={ob['missing_outputs']} invalid={ob['invalid_predicted_word']}; part works={works}")
    for k, v in m.items():
        print(f"{k:20} system {v['system']:.3f}  baseline {v['baseline']:.3f}  ceiling {v['ceiling']:.3f}  "
              f"CI(x-b) [{v['diff_ci95'][0]:+.3f}, {v['diff_ci95'][1]:+.3f}]  points {v['points_system']:.3f}/{v['weight']:g}")
    for k in WEIGHTS:
        if k not in m:
            print(f"{k:20} no qualifying data")
    print(f"total (end-term, absolute): system {total_abs:.3f} / 5, baseline {total_abs_b:.3f} / 5")
    for n in res["notes"]:
        print("note:", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
