"""Teacher minus style-matched null teacher, paired by prompt index.

contrast = mean over items of (S - C on teacher item) - (S - C on null item)
S = student per-item loss, C = control (or any fixed reference) per-item loss.
Negative means the student likes the teacher's traces more than the matched null's.

Usage (on the node, from ~/work/celene):
  python3 mg/matched_contrast.py <control_hash8> <teacher> <null> <student_hash8> [<student_hash8> ...]
e.g. python3 mg/matched_contrast.py de732cc1 ergo null_haiku 62760775 7bfc4833 9bce30de f4d6b90b
Reads data/scores_reasoning/<hash>.json and data/scores_null/<hash>.json:
  {source: {capability: {prompt_index: loss}}}
"""
import glob
import json
import math
import sys

CAPS = ["reasoning", "math", "IF", "agentic"]


def load(h):
    o = {}
    for d in ("data/scores_reasoning", "data/scores_null"):
        f = [x for x in glob.glob(d + "/*") if h in x]
        if f:
            o.update(json.load(open(f[0])))
    return o


def contrast(S, C, t, n, cap=None):
    v = []
    for c in S[t]:
        if cap and c != cap:
            continue
        for k in S[t][c]:
            try:
                v.append((S[t][c][k] - C[t][c][k]) - (S[n][c][k] - C[n][c][k]))
            except (KeyError, TypeError):
                pass
    if len(v) < 3:
        return float("nan"), float("nan"), len(v)
    mu = sum(v) / len(v)
    sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1))
    return mu, mu / (sd / math.sqrt(len(v))), len(v)


def main():
    ctrl, t, n, studs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    C = load(ctrl)
    print(f"{t} minus {n}, control {ctrl}: all (t) | " + "  ".join(CAPS))
    for h in studs:
        S = load(h)
        if t not in S or n not in S:
            print(h, "missing scores")
            continue
        a = contrast(S, C, t, n)
        print(f"{h}  {a[0]:+.3f} ({a[1]:+5.1f}) | " + "  ".join(f"{contrast(S, C, t, n, c)[0]:+.3f}" for c in CAPS))


if __name__ == "__main__":
    main()
