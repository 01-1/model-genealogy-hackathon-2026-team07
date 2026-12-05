"""Reverse-engineer the scoring rule with free dry runs on the public students.

Usage (on the node, with TEAM_API_KEY exported):
    uv run --locked python mg/probe_scoring.py [--student <id>]

Each probe is a full-matrix prediction for ONE public student; we print the
returned public score so the scoring formula can be inferred. Dry runs do not
consume the official cooldown.
"""
import argparse
import json
import os
import sys
import time
import urllib.request
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mg.config import CAPABILITIES, TEACHERS  # noqa: E402

SERVER = os.environ.get("GENEALOGY_SERVER_URL", "https://llmgenealogy.com")


def post(pred: dict, dry_run: bool = True) -> dict:
    key = os.environ["TEAM_API_KEY"]
    url = f"{SERVER}/v1/submissions" + ("?dry_run=true" if dry_run else "")
    req = urllib.request.Request(
        url,
        data=json.dumps(pred).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "ModelGenealogyStarter/0.1.0"},
        method="POST",
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code == 429:
                wait = int(e.headers.get("Retry-After", "30"))
                print(f"429, waiting {wait}s", file=sys.stderr)
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code}: {body}") from e
    raise RuntimeError("gave up after retries")


def matrix(fill) -> dict:
    """fill(cap, teacher) -> cell value (prob float, {'mean','variance'}, or None)."""
    out = {}
    for cap in CAPABILITIES:
        row = {}
        for t in TEACHERS:
            v = fill(cap, t)
            if v is not None:
                row[t] = v
        if row:
            out[cap] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", help="public student id (default: first with nonzero truth)")
    ap.add_argument("--students-json", default=os.path.join(ROOT, "students.json"))
    args = ap.parse_args()
    students = json.load(open(args.students_json))
    pub = {k: v for k, v in students.items() if v["split"] == "public"}
    sid = args.student
    if sid is None:
        sid = next(k for k, v in pub.items() if any(x for c in v["token_truth"].values() for x in c.values()))
    truth = pub[sid]["token_truth"]
    nz = {(c, t): v for c in truth for t, v in truth[c].items() if v}
    print("student", sid, "nonzero truth", nz)

    def truth_prob(cap, t):
        return 1.0 if truth[cap][t] else 0.0

    probes = {
        "all_zero(empty)": {},
        "all_zero(explicit)": matrix(lambda c, t: 0.0),
        "truth_probs": matrix(truth_prob),
        "inverted_probs": matrix(lambda c, t: 1.0 - truth_prob(c, t)),
        "uniform_0.5": matrix(lambda c, t: 0.5),
        "truth_prob_0.9": matrix(lambda c, t: 0.9 if truth[c][t] else 0.1),
        "truth_tokens_exact": matrix(lambda c, t: {"mean": truth[c][t]} if truth[c][t] else None),
        "truth_tokens_exact_var1": matrix(lambda c, t: {"mean": truth[c][t], "variance": 1.0} if truth[c][t] else None),
        "truth_tokens_exact_var100": matrix(lambda c, t: {"mean": truth[c][t], "variance": 100.0} if truth[c][t] else None),
        "truth_tokens_half": matrix(lambda c, t: {"mean": truth[c][t] / 2} if truth[c][t] else None),
        "truth_tokens_double": matrix(lambda c, t: {"mean": truth[c][t] * 2} if truth[c][t] else None),
        "tokens_everywhere_10": matrix(lambda c, t: {"mean": 10.0}),
        "one_true_cell_prob1": None,  # filled below
    }
    first = next(iter(nz)) if nz else None
    if first:
        probes["one_true_cell_prob1"] = matrix(lambda c, t: 1.0 if (c, t) == first else None)
        probes["one_false_cell_prob1"] = matrix(
            lambda c, t: 1.0 if (not truth[c][t] and (c, t) != first and t == TEACHERS[-1] and c == CAPABILITIES[0]) else None
        )
    results = {}
    for name, m in probes.items():
        if m is None:
            continue
        r = post({sid: m})
        score = r.get("public_score")
        per = r.get("public_student_scores")
        results[name] = (score, per)
        print(f"{name:28s} public_score={score}  per_student={per}")
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    json.dump(results, open(os.path.join(ROOT, "data", f"probe_{sid.split('/')[-1][:8]}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
