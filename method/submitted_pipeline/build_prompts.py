"""Build ~/work/mathhard/prompts.json: 100 MATH-train level 4-5 problems, stratified by subject, seed 0.
Excludes anything in MATH-500. Same format as data/prompts.json: {"math": [{"user": problem}]}."""
import glob, json, os, random
import pandas as pd
W = os.path.expanduser("~/work/")
m500 = set(pd.read_parquet(W + "stylo/raw/math500.parquet")["problem"].str.strip())
rng = random.Random(0)
subjects = sorted(glob.glob(W + "mathhard/raw/**/*.parquet", recursive=True))
per = {s: 100 // len(subjects) + (i < 100 % len(subjects)) for i, s in enumerate(subjects)}
items = []
for s in subjects:
    df = pd.read_parquet(s)
    df = df[df["level"].isin(["Level 4", "Level 5"]) & ~df["problem"].str.strip().isin(m500)]
    rows = df.to_dict("records"); rng.shuffle(rows)
    for r in rows[: per[s]]:
        items.append({"user": r["problem"].strip(), "subject": r["type"], "level": r["level"]})
rng.shuffle(items)
json.dump({"math": items}, open(W + "mathhard/prompts.json", "w"), indent=1)
print(len(items), {k: sum(i["subject"] == k for i in items) for k in sorted({i["subject"] for i in items})})
