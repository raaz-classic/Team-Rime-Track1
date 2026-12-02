"""Part 3 selection (Appendix A). Run on 3 Dec when the seed and candidates are released.

Usage:
  python select_part3.py --seed 123 --candidates pooled_part3_replies.txt --selection part3_replies_hi-en --m 25 --own-team 0000 --out selected_hi-en.txt
  python select_part3.py --seed 123 --candidates pooled_speakers.txt --selection part3_speaker --m 1 --own-team 0000 --out selected_speaker.txt

--candidates : one pooled ID per line, formatted team_id/item_id (for example 0007/rep_hi_012)
--own-team   : your team ID; your own items are excluded
Output       : one selected ID per line; the SHA-256 of the output file is printed.
"""
import argparse
import hashlib
import sys

SELECTIONS = {"part3_speaker", "part3_replies_hi-en", "part3_replies_ta-en"}


def draw_key(seed, selection, item_id):
    """Hash 'seed|selection|item_id' (UTF-8, literal '|', no spaces or newline)."""
    text = f"{seed}|{selection}|{item_id}"
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def select(seed, selection, candidates, m):
    # Sort by hash (unsigned hex integer), ties broken by ID in UTF-8 byte order.
    ranked = sorted(candidates, key=lambda i: (draw_key(seed, selection, i), i.encode("utf-8")))
    return ranked[:m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True, type=str, help="published nonnegative integer, decimal, no leading zeros")
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--selection", required=True, choices=sorted(SELECTIONS))
    ap.add_argument("--m", required=True, type=int)
    ap.add_argument("--own-team", required=True, help="your team ID; your items are excluded")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if not a.seed.isdigit() or (len(a.seed) > 1 and a.seed[0] == "0"):
        sys.exit("seed must be a nonnegative integer in decimal without leading zeros")

    with open(a.candidates, encoding="utf-8") as f:
        ids = [line.strip() for line in f if line.strip()]
    # Keep only pooled items from other teams.
    cands = [i for i in ids if i.split("/", 1)[0] != a.own_team]
    if len(set(cands)) != len(cands):
        sys.exit("duplicate IDs in candidate list")

    chosen = select(a.seed, a.selection, cands, a.m)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:  # no BOM, trailing newline per line
        f.write("\n".join(chosen) + "\n")
    with open(a.out, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    print(f"{a.selection}: {len(cands)} candidates, selected {len(chosen)}")
    print(f"output sha256: {digest}")


if __name__ == "__main__":
    main()
