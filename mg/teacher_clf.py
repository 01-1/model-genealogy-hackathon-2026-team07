#!/usr/bin/env python3
"""Teacher-identification text classifier (CPU only).

Two text views per teacher item: RESPONSE (visible answer) and TRACE (reasoning).
Features: TF-IDF word 1-2grams + char 3-5grams (sublinear tf, min_df=2).
Model: LogisticRegression(class_weight="balanced") -> predict_proba + decision_function.
Variants: 9-way over teachers; 10-way with the three null teachers merged as "other".
Evaluation: GroupKFold by prompt index i (same prompt never in train and test).

Usage (run with /home/team07/work/celene/clsenv/bin/python):
  teacher_clf.py train                       # CV eval, fit, save pkl + report
  teacher_clf.py apply <gens.jsonl> --view response [--variant teachers|other]
  teacher_clf.py apply-all [--gens-dir DIR] [--view response]   # -> style_votes.json

Student generations (found 2026-12-05): /home/team07/work/stylo/gens/<student_hash>.jsonl
  fields: cap (math|reasoning|IF|agentic|identity), i, ntok, raw, response.
  No reasoning field -> only the response view applies to students.
  Student prompts come from /home/team07/work/stylo/prompts2.json and are a
  DIFFERENT prompt set from the teacher prompts (0/800 overlap), so there is no
  prompt leakage between teacher training data and student scoring.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
import sys, json, glob, pickle, argparse, time
from collections import Counter, defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

TEACHER_DIR = "/home/team07/work/full/teacher_out"
NULL_DIR = "/home/team07/work/celene/data/null_teacher_out"
DATA_DIR = "/home/team07/work/celene/data"
STUDENTS_JSON = "/home/team07/work/celene/students.json"
GENS_DIR = "/home/team07/work/stylo/gens"
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
NULLS = ["haiku", "deepseek", "gemini"]
CAPS = ["reasoning", "math", "IF", "agentic"]
VIEW_FIELD = {"response": "response", "trace": "reasoning"}
MIN_CLASS = 20          # classes with fewer non-empty items in a view are dropped (documented)
N_SPLITS = 5


def model_path(view, variant):
    suf = "" if variant == "teachers" else "_other"
    return os.path.join(DATA_DIR, f"teacher_clf_{view}{suf}.pkl")


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_view(view, variant):
    """Return texts, labels, groups(i), caps, per-class counts for a view/variant."""
    field = VIEW_FIELD[view]
    srcs = [(t, os.path.join(TEACHER_DIR, f"{t}.jsonl"), t) for t in TEACHERS]
    if variant == "other":
        srcs += [(f"null_{n}", os.path.join(NULL_DIR, f"null_{n}.jsonl"), "other") for n in NULLS]
    texts, labels, groups, caps, raw_counts = [], [], [], [], {}
    for name, path, label in srcs:
        n = 0
        for r in read_jsonl(path):
            t = r.get(field) or ""
            if not t.strip():
                continue
            texts.append(t); labels.append(label); groups.append(int(r["i"])); caps.append(r["cap"]); n += 1
        raw_counts[name] = n
    cnt = Counter(labels)
    keep = {c for c, n in cnt.items() if n >= MIN_CLASS}
    dropped = {c: cnt[c] for c in cnt if c not in keep}
    idx = [k for k, l in enumerate(labels) if l in keep]
    sel = lambda xs: [xs[k] for k in idx]
    return dict(texts=sel(texts), labels=sel(labels), groups=np.array(sel(groups)), caps=sel(caps),
                counts=raw_counts, class_counts={c: cnt[c] for c in sorted(keep)}, dropped=dropped)


def make_pipeline(kind="logreg"):
    feats = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 lowercase=False, token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=300000)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
                                 lowercase=False, max_features=500000)),
    ])
    if kind == "logreg":
        clf = LogisticRegression(C=20.0, class_weight="balanced", max_iter=3000)
    else:
        clf = LinearSVC(C=1.0, class_weight="balanced")
    return Pipeline([("feats", feats), ("clf", clf)])


def pair_confusion(y_true, y_pred, a, b):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    na, nb = int((y_true == a).sum()), int((y_true == b).sum())
    a_as_b = int(((y_true == a) & (y_pred == b)).sum())
    b_as_a = int(((y_true == b) & (y_pred == a)).sum())
    return {f"{a}_total": na, f"{b}_total": nb, f"{a}_pred_{b}": a_as_b, f"{b}_pred_{a}": b_as_a,
            f"{a}_pred_{b}_rate": round(a_as_b / na, 3) if na else None,
            f"{b}_pred_{a}_rate": round(b_as_a / nb, 3) if nb else None,
            "pair_only_accuracy": round(float((y_pred[np.isin(y_true, [a, b])] == y_true[np.isin(y_true, [a, b])]).mean()), 3)
            if na + nb else None}


def group_confusion(y_true, y_pred, grp):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    grp = [g for g in grp if g in set(y_true)]
    sub = confusion_matrix(y_true, y_pred, labels=grp)
    m = np.isin(y_true, grp)
    within = int(sum(sub[i, j] for i in range(len(grp)) for j in range(len(grp)) if i != j))
    return {"labels": grp, "matrix": sub.tolist(), "n_in_group": int(m.sum()),
            "within_group_misclass": within, "within_group_misclass_rate": round(within / m.sum(), 3) if m.sum() else None,
            "group_accuracy": round(float((y_pred[m] == y_true[m]).mean()), 3) if m.sum() else None}


def cross_validate(view, variant, data, kind="logreg"):
    texts, y, g, caps = data["texts"], np.array(data["labels"]), data["groups"], np.array(data["caps"])
    pred = np.empty(len(y), dtype=object)
    gkf = GroupKFold(n_splits=N_SPLITS)
    for fold, (tr, te) in enumerate(gkf.split(texts, y, g)):
        pipe = make_pipeline(kind)
        pipe.fit([texts[k] for k in tr], y[tr])
        pred[te] = pipe.predict([texts[k] for k in te])
    labels = sorted(set(y))
    rep = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    out = {
        "n": int(len(y)), "classes": labels,
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "per_class": {c: {"precision": round(rep[c]["precision"], 3), "recall": round(rep[c]["recall"], 3),
                          "f1": round(rep[c]["f1-score"], 3), "support": int(rep[c]["support"])} for c in labels},
        "per_cap_accuracy": {c: round(float((pred[caps == c] == y[caps == c]).mean()), 3) for c in CAPS if (caps == c).any()},
        "confusion_matrix": {"labels": labels, "matrix": confusion_matrix(y, pred, labels=labels).tolist()},
    }
    if "large" in labels and "large3" in labels:
        out["large_vs_large3"] = pair_confusion(y, pred, "large", "large3")
    out["beam_inkling_ergo"] = group_confusion(y, pred, ["beam", "inkling", "ergo"])
    return out


def print_cv(view, variant, cv):
    print(f"\n=== {view.upper()} view / {variant} ({cv['n']} items, {len(cv['classes'])} classes) ===")
    print(f"accuracy {cv['accuracy']:.3f}  macro-F1 {cv['macro_f1']:.3f}  per-cap {cv['per_cap_accuracy']}")
    print(f"{'class':10s} {'prec':>6s} {'rec':>6s} {'f1':>6s} {'n':>5s}")
    for c, m in cv["per_class"].items():
        print(f"{c:10s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} {m['support']:5d}")
    if "large_vs_large3" in cv:
        print("large/large3:", cv["large_vs_large3"])
    print("beam/inkling/ergo:", cv["beam_inkling_ergo"])
    labs = cv["confusion_matrix"]["labels"]
    print("confusion (rows=true, cols=pred):", labs)
    for l, row in zip(labs, cv["confusion_matrix"]["matrix"]):
        print(f"  {l:10s}", " ".join(f"{v:4d}" for v in row))


def train(args):
    report = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "features": "tfidf word1-2 + char3-5, sublinear, min_df=2, no lowercasing",
              "model": "LogisticRegression(C=20, class_weight=balanced)", "cv": f"GroupKFold({N_SPLITS}) by prompt index i",
              "min_class_items": MIN_CLASS, "views": {}}
    for view in ["response", "trace"]:
        report["views"][view] = {}
        for variant in ["teachers", "other"]:
            data = load_view(view, variant)
            print(f"\n[{view}/{variant}] non-empty counts per source: {data['counts']}")
            if data["dropped"]:
                print(f"[{view}/{variant}] dropped classes (< {MIN_CLASS} items): {data['dropped']}")
            t0 = time.time()
            cv = cross_validate(view, variant, data, "logreg")
            cv["counts_per_source"] = data["counts"]; cv["class_counts"] = data["class_counts"]; cv["dropped_classes"] = data["dropped"]
            print_cv(view, variant, cv)
            if args.svm_check:
                cv_svm = cross_validate(view, variant, data, "svm")
                cv["linearsvc_accuracy"] = cv_svm["accuracy"]; cv["linearsvc_macro_f1"] = cv_svm["macro_f1"]
                print(f"LinearSVC reference: accuracy {cv_svm['accuracy']:.3f} macro-F1 {cv_svm['macro_f1']:.3f}")
            print(f"cv time {time.time()-t0:.1f}s")
            pipe = make_pipeline("logreg").fit(data["texts"], data["labels"])
            p = model_path(view, variant)
            with open(p, "wb") as f:
                pickle.dump({"pipeline": pipe, "classes": list(pipe.classes_), "view": view, "variant": variant,
                             "class_counts": data["class_counts"], "created": report["created"]}, f)
            cv["model_path"] = p
            report["views"][view][variant] = cv
            print(f"saved {p}")
    rp = os.path.join(DATA_DIR, "teacher_clf_report.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nreport -> {rp}")


_MODELS = {}


def load_model(view, variant="teachers"):
    key = (view, variant)
    if key not in _MODELS:
        with open(model_path(view, variant), "rb") as f:
            _MODELS[key] = pickle.load(f)
    return _MODELS[key]


def score_student(texts, view="response", variant="teachers"):
    """Mean predicted-probability and mean decision-function vectors over the classes
    for a list of one student's generated texts (empty strings skipped)."""
    m = load_model(view, variant)
    texts = [t for t in texts if t and t.strip()]
    if not texts:
        return {"n": 0, "proba": {}, "decision": {}, "vote_frac": {}}
    pipe = m["pipeline"]
    X = pipe.named_steps["feats"].transform(texts)
    clf = pipe.named_steps["clf"]
    proba = clf.predict_proba(X).mean(0)
    dec = clf.decision_function(X)
    if dec.ndim == 1:
        dec = np.stack([-dec, dec], 1)
    pred = clf.classes_[dec.argmax(1)]
    votes = Counter(pred)
    cls = list(clf.classes_)
    return {"n": len(texts),
            "proba": {c: float(round(proba[k], 4)) for k, c in enumerate(cls)},
            "decision": {c: float(round(dec[:, k].mean(), 4)) for k, c in enumerate(cls)},
            "vote_frac": {c: round(votes.get(c, 0) / len(texts), 4) for c in cls}}


def student_texts(path, field="response", caps=CAPS):
    rows = read_jsonl(path)
    by_cap = defaultdict(list)
    for r in rows:
        if r.get("cap") not in caps:
            continue           # skip the 5 'identity' prompts
        t = r.get(field) or ""
        if t.strip():
            by_cap[r["cap"]].append(t)
    return by_cap


def fmt_dist(d, k=None):
    items = sorted(d.items(), key=lambda kv: -kv[1])
    return "  ".join(f"{c}={v:.3f}" for c, v in (items if k is None else items[:k]))


def apply_one(args):
    by_cap = student_texts(args.gens, args.field)
    all_texts = [t for ts in by_cap.values() for t in ts]
    s = score_student(all_texts, args.view, args.variant)
    print(f"{args.gens}: {s['n']} texts, view={args.view}, variant={args.variant}")
    print("mean proba   :", fmt_dist(s["proba"]))
    print("mean decision:", fmt_dist(s["decision"]))
    print("argmax votes :", fmt_dist(s["vote_frac"]))
    for cap in CAPS:
        if by_cap.get(cap):
            sc = score_student(by_cap[cap], args.view, args.variant)
            print(f"  [{cap:9s} n={sc['n']:3d}] {fmt_dist(sc['proba'], 4)}")


def apply_all(args):
    students = json.load(open(STUDENTS_JSON))
    by_hash = {k.split("/")[-1]: k for k in students}
    votes, votes_other, by_cap_votes = {}, {}, {}
    files = sorted(glob.glob(os.path.join(args.gens_dir, "*.jsonl")))
    for p in files:
        stem = os.path.basename(p)[:-6]
        sid = by_hash.get(stem, stem)
        by_cap = student_texts(p, args.field)
        all_texts = [t for ts in by_cap.values() for t in ts]
        if not all_texts:
            print(f"skip {stem}: no texts"); continue
        votes[sid] = score_student(all_texts, args.view, "teachers")["proba"]
        votes_other[sid] = score_student(all_texts, args.view, "other")["proba"]
        by_cap_votes[sid] = {cap: score_student(ts, args.view, "teachers")["proba"] for cap, ts in by_cap.items()}
    out = os.path.join(DATA_DIR, "style_votes.json")
    json.dump(votes, open(out, "w"), indent=1)
    json.dump(votes_other, open(os.path.join(DATA_DIR, "style_votes_other.json"), "w"), indent=1)
    json.dump(by_cap_votes, open(os.path.join(DATA_DIR, "style_votes_by_cap.json"), "w"), indent=1)
    print(f"wrote {out} ({len(votes)} students), style_votes_other.json, style_votes_by_cap.json")
    # labeled public students
    print(f"\nLabeled public students (view={args.view}): top-3 predicted teachers vs truth")
    print(f"{'student':12s} {'truth (cap:teacher)':42s} top-3 mean proba (9-way) | other-variant top")
    for sid, meta in students.items():
        tt = meta.get("token_truth")
        if not tt or sid not in votes:
            continue
        truth = sorted({t for cap in tt for t, v in tt[cap].items() if v > 0})
        truth_caps = "; ".join(f"{cap}:{','.join(t for t, v in tt[cap].items() if v > 0)}" for cap in tt if any(v > 0 for v in tt[cap].values()))
        truth_s = truth_caps or "none (control)"
        top3 = sorted(votes[sid].items(), key=lambda kv: -kv[1])[:3]
        topo = max(votes_other[sid].items(), key=lambda kv: kv[1])
        hit = "HIT" if truth and top3[0][0] in truth else ("ok-top3" if truth and any(t in truth for t, _ in top3) else ("-" if not truth else "MISS"))
        print(f"{sid.split('/')[-1][:12]:12s} {truth_s[:42]:42s} {fmt_dist(dict(top3))} | {topo[0]}={topo[1]:.3f}  {hit}")
        if truth:
            per_cap = by_cap_votes[sid]
            for cap in tt:
                tc = [t for t, v in tt[cap].items() if v > 0]
                if tc and cap in per_cap:
                    print(f"    {cap:9s} truth={','.join(tc):10s} pred: {fmt_dist(per_cap[cap], 3)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--svm-check", action="store_true", help="also report LinearSVC CV accuracy")
    a = sub.add_parser("apply"); a.add_argument("gens"); a.add_argument("--view", default="response", choices=["response", "trace"])
    a.add_argument("--variant", default="teachers", choices=["teachers", "other"]); a.add_argument("--field", default=None)
    aa = sub.add_parser("apply-all"); aa.add_argument("--gens-dir", default=GENS_DIR)
    aa.add_argument("--view", default="response", choices=["response", "trace"]); aa.add_argument("--field", default=None)
    args = ap.parse_args()
    if getattr(args, "field", None) is None and args.cmd != "train":
        args.field = VIEW_FIELD[args.view]
    {"train": train, "apply": apply_one, "apply-all": apply_all}[args.cmd](args)


if __name__ == "__main__":
    main()
