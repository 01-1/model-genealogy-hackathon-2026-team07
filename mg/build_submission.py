"""Turn a scores tensor (student x capability x teacher) into a submission JSON.

Input: data/scores.json = {student_id: {cap: {teacher: value}}} where value is
either a probability or {"mean": M, "variance": V}. Writes data/submission.json
covering every manifest student (empty object for any missing). Official
submission is NOT sent here; use --post-dry to score public subset only.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mg.probe_scoring import post  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=os.path.join(ROOT, "data", "scores.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "submission.json"))
    ap.add_argument("--post-dry", action="store_true", help="dry-run the public subset")
    args = ap.parse_args()
    students = json.load(open(os.path.join(ROOT, "students.json")))
    scores = json.load(open(args.scores)) if os.path.exists(args.scores) else {}
    sub = {sid: scores.get(sid, {}) for sid in students}
    json.dump(sub, open(args.out, "w"), indent=1)
    print("wrote", args.out, "students:", len(sub), "non-empty:", sum(bool(v) for v in sub.values()))
    if args.post_dry:
        pub = {k: v for k, v in sub.items() if students[k]["split"] == "public"}
        r = post(pub, dry_run=True)
        print("dry-run public_score:", r.get("public_score"))
        for k, v in (r.get("public_student_scores") or {}).items():
            print("  ", k.split("/")[-1][:8], v)


if __name__ == "__main__":
    main()
