"""Text terseness statistics shared by the matched-null scripts."""
import re
WORD = re.compile(r"[A-Za-z']+|\d+(?:\.\d+)?")
ART = {"the", "a", "an"}
def one(t):
    t = t[:2500]  # roughly the first 512 tokens, which is what gets scored
    sents = [s for s in re.split(r"(?<=[.!?:])\s+|\n+", t) if WORD.search(s)]
    w = [x.lower() for x in WORD.findall(t)]
    nw = max(1, len(w))
    return {"wps": len(w) / max(1, len(sents)), "need": 100 * sum(x == "need" for x in w) / nw,
            "lets": 100 * len(re.findall(r"\blet'?s\b|\blet us\b", t.lower())) / nw,
            "art": 100 * sum(x in ART for x in w) / nw, "chars": len(t), "nw": len(w)}
def stats(texts):
    rows = [one(t) for t in texts]
    k = rows[0].keys()
    d = {x: sum(r[x] for r in rows) / len(rows) for x in k}; d["n"] = len(rows)
    return d
def fmt(d):
    return "%4d   %6.1f   %6.2f     %6.2f     %6.2f   %6.0f" % (d["n"], d["wps"], d["need"], d["lets"], d["art"], d["chars"])
