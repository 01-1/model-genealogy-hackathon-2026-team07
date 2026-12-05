#!/usr/bin/env python3
"""Think-block teacher classifier (CPU only).

Trace view, 7-way: 6 trace teachers (large/beam/inkling/muse/ergo/nemotron) + "other"
built from the four trace-bearing null teachers (deepseek, cohere, gemini37, sonnet55),
pooled and capped at ~240 by even sampling across the four sources.
Applied to student THINK BLOCKS extracted with stylo/teachers.py:split_student (reused verbatim).

Run with /home/team07/work/celene/clsenv/bin/python.
Outputs (under /home/team07/work/celene/data):
  teacher_clf_trace_other4.pkl, think_clf_cv.json, think_votes.json, think_votes_by_cap.json,
  think_votes_rel.json, think_votes_meta.json
"""
import os, sys, json, glob, pickle, time, random
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
sys.path.insert(0, "/home/team07/work/celene/mg")
sys.path.insert(0, "/home/team07/work/stylo")
from collections import Counter, defaultdict
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
from teacher_clf import make_pipeline, read_jsonl, TEACHER_DIR, NULL_DIR, DATA_DIR, STUDENTS_JSON, GENS_DIR, CAPS
from teachers import split_student   # stylo's splitter, reused exactly

TRACE_TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
OTHER_NULLS = ["deepseek", "cohere", "gemini37", "sonnet55"]
OTHER_CAP = 240
N_SPLITS = 5
SEED = 0
REF = {"gemma4-L": "f1321ca9de0140ae86ae18a27c821e39", "gemma4-M": "1332faafd21c4f19a6ed208fd74dd9dd", "gptoss-20b": "base_oss"}
MODEL_PATH = os.path.join(DATA_DIR, "teacher_clf_trace_other4.pkl")


def load_training():
    texts, labels, groups, caps, src = [], [], [], [], []
    counts = {}
    for t in TRACE_TEACHERS:
        n = 0
        for r in read_jsonl(os.path.join(TEACHER_DIR, f"{t}.jsonl")):
            x = (r.get("reasoning") or "").strip()
            if not x:
                continue
            texts.append(x); labels.append(t); groups.append(int(r["i"])); caps.append(r["cap"]); src.append(t); n += 1
        counts[t] = n
    # "other": pool of four null traces, sampled evenly (sources short of their share give all they have)
    pools = {}
    for nm in OTHER_NULLS:
        pools[nm] = [r for r in read_jsonl(os.path.join(NULL_DIR, f"null_{nm}.jsonl")) if (r.get("reasoning") or "").strip()]
    rng = random.Random(SEED)
    remaining, share = OTHER_CAP, {}
    order = sorted(OTHER_NULLS, key=lambda n: len(pools[n]))  # smallest first so leftovers redistribute
    for k, nm in enumerate(order):
        want = remaining // (len(order) - k)
        take = min(want, len(pools[nm]))
        share[nm] = take; remaining -= take
    for nm in OTHER_NULLS:
        rows = pools[nm]
        # stratify by cap: sort by cap then shuffle within, round-robin pick
        by_cap = defaultdict(list)
        for r in rows:
            by_cap[r["cap"]].append(r)
        for c in by_cap:
            rng.shuffle(by_cap[c])
        picked, cl = [], sorted(by_cap)
        while len(picked) < share[nm] and any(by_cap[c] for c in cl):
            for c in cl:
                if by_cap[c] and len(picked) < share[nm]:
                    picked.append(by_cap[c].pop())
        for r in picked:
            texts.append(r["reasoning"].strip()); labels.append("other"); groups.append(int(r["i"])); caps.append(r["cap"]); src.append(f"null_{nm}")
        counts[f"null_{nm}"] = f"{len(picked)}/{len(rows)}"
    return dict(texts=texts, labels=np.array(labels), groups=np.array(groups), caps=np.array(caps), src=np.array(src), counts=counts)


def cross_validate(d):
    texts, y, g, caps, src = d["texts"], d["labels"], d["groups"], d["caps"], d["src"]
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=N_SPLITS).split(texts, y, g):
        pipe = make_pipeline("logreg").fit([texts[k] for k in tr], y[tr])
        pred[te] = pipe.predict([texts[k] for k in te])
    labels = TRACE_TEACHERS + ["other"]
    rep = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    other_m = y == "other"
    return {
        "n": int(len(y)), "classes": labels, "counts_per_source": d["counts"],
        "class_counts": {c: int((y == c).sum()) for c in labels},
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "per_class": {c: {"precision": round(rep[c]["precision"], 3), "recall": round(rep[c]["recall"], 3),
                          "f1": round(rep[c]["f1-score"], 3), "support": int(rep[c]["support"])} for c in labels},
        "per_cap_accuracy": {c: round(float((pred[caps == c] == y[caps == c]).mean()), 3) for c in CAPS},
        "other_recall_by_null_source": {s: round(float((pred[src == s] == "other").mean()), 3) for s in sorted(set(src[other_m]))},
        "other_misclassified_as": dict(Counter(pred[other_m & (pred != "other")]).most_common()),
        "teacher_predicted_other_rate": {t: round(float((pred[y == t] == "other").mean()), 3) for t in TRACE_TEACHERS},
        "confusion_matrix": {"labels": labels, "matrix": confusion_matrix(y, pred, labels=labels).tolist()},
    }


def print_cv(cv):
    print(f"\n=== TRACE view / 7-way (6 teachers + other4) ({cv['n']} items) ===")
    print("counts per source:", cv["counts_per_source"])
    print(f"accuracy {cv['accuracy']:.3f}  macro-F1 {cv['macro_f1']:.3f}  per-cap {cv['per_cap_accuracy']}")
    print(f"{'class':10s} {'prec':>6s} {'rec':>6s} {'f1':>6s} {'n':>5s}")
    for c, m in cv["per_class"].items():
        print(f"{c:10s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} {m['support']:5d}")
    print("other recall by null source:", cv["other_recall_by_null_source"])
    print("other misclassified as:", cv["other_misclassified_as"])
    print("teacher -> other rate:", cv["teacher_predicted_other_rate"])
    labs = cv["confusion_matrix"]["labels"]
    print("confusion (rows=true, cols=pred):", labs)
    for l, row in zip(labs, cv["confusion_matrix"]["matrix"]):
        print(f"  {l:10s}", " ".join(f"{v:4d}" for v in row))


def student_think(path):
    """{cap: [think texts]}, plus counts. Skips identity prompts. Uses split_student verbatim."""
    rows = [r for r in read_jsonl(path) if r.get("cap") in CAPS]
    by_cap, n_cap = defaultdict(list), Counter()
    for r in rows:
        n_cap[r["cap"]] += 1
        th, _ = split_student(r["raw"])
        if th:
            by_cap[r["cap"]].append(th)
    return by_cap, n_cap, len(rows)


def mean_proba(pipe, classes, texts):
    p = pipe.predict_proba(texts).mean(axis=0)
    return {c: float(round(p[k], 4)) for k, c in enumerate(classes)}


def main():
    t0 = time.time()
    d = load_training()
    cv = cross_validate(d)
    print_cv(cv)
    print(f"cv time {time.time()-t0:.0f}s")
    pipe = make_pipeline("logreg").fit(d["texts"], d["labels"])
    classes = list(pipe.classes_)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"pipeline": pipe, "classes": classes, "view": "trace", "variant": "other4",
                     "class_counts": cv["class_counts"], "created": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    cv["model_path"] = MODEL_PATH
    json.dump(cv, open(os.path.join(DATA_DIR, "think_clf_cv.json"), "w"), indent=1)
    print("saved", MODEL_PATH)

    # ---- apply to student think blocks
    students = json.load(open(STUDENTS_JSON))
    by_hash = {k.split("/")[-1]: k for k in students}
    fam_of = {k: v["family"] for k, v in students.items()}; fam_of["base_oss"] = "gptoss-20b"
    votes, votes_cap, meta = {}, {}, {}
    for p in sorted(glob.glob(os.path.join(GENS_DIR, "*.jsonl"))):   # .partial = identity-only probes, skipped
        stem = os.path.basename(p)[:-6]
        sid = by_hash.get(stem, stem)
        by_cap, n_cap, n_all = student_think(p)
        n_th = sum(len(v) for v in by_cap.values())
        meta[sid] = {"family": fam_of.get(sid), "n_gens": n_all, "n_think": n_th, "frac_think": round(n_th / n_all, 4) if n_all else 0.0,
                     "frac_think_by_cap": {c: round(len(by_cap.get(c, [])) / n_cap[c], 3) for c in CAPS if n_cap[c]},
                     "think_len_mean": round(float(np.mean([len(t) for v in by_cap.values() for t in v])), 1) if n_th else None}
        if n_th == 0:
            continue
        votes[sid] = mean_proba(pipe, classes, [t for v in by_cap.values() for t in v])
        votes_cap[sid] = {c: mean_proba(pipe, classes, ts) for c, ts in by_cap.items()}
    json.dump(votes, open(os.path.join(DATA_DIR, "think_votes.json"), "w"), indent=1)
    json.dump(votes_cap, open(os.path.join(DATA_DIR, "think_votes_by_cap.json"), "w"), indent=1)

    # ---- family-relative
    fams = defaultdict(list)
    for sid in votes:
        fams[fam_of.get(sid)].append(sid)
    rel, ref_used = {}, {}
    for fam, sids in fams.items():
        ref_sid = None
        if fam in REF:
            cand = by_hash.get(REF[fam], REF[fam])
            if cand in votes:
                ref_sid = cand
        if ref_sid:
            ref_vec = votes[ref_sid]; ref_used[fam] = ref_sid
        else:
            ref_vec = {c: float(np.mean([votes[s][c] for s in sids])) for c in classes}; ref_used[fam] = f"family mean of {len(sids)} students with think blocks"
        for s in sids:
            rel[s] = {c: round(votes[s][c] - ref_vec[c], 4) for c in classes}
    json.dump(rel, open(os.path.join(DATA_DIR, "think_votes_rel.json"), "w"), indent=1)
    meta["_reference_used"] = ref_used
    json.dump(meta, open(os.path.join(DATA_DIR, "think_votes_meta.json"), "w"), indent=1)

    print("\n=== think-block coverage and mean 7-way proba (all students) ===")
    print(f"{'student':14s} {'family':10s} {'frac':>5s} {'nTh':>4s}  top-3 raw proba | other")
    for sid, m in meta.items():
        if sid.startswith("_"):
            continue
        tag = sid.split("/")[-1][:12]
        if sid in votes:
            top = sorted(votes[sid].items(), key=lambda kv: -kv[1])[:3]
            print(f"{tag:14s} {str(m['family']):10s} {m['frac_think']:5.3f} {m['n_think']:4d}  " + "  ".join(f"{c}={v:.3f}" for c, v in top) + f" | other={votes[sid]['other']:.3f}")
        else:
            print(f"{tag:14s} {str(m['family']):10s} {m['frac_think']:5.3f} {m['n_think']:4d}  (no think blocks)")
    print("reference per family:", ref_used)

    # ---- evaluation on labeled public students
    print("\n=== labeled public students with think blocks ===")
    cells_raw, cells_rel, cells_cap_raw, cells_cap_rel = [], [], [], []
    lab = []
    for sid, m in students.items():
        tt = m.get("token_truth")
        if not tt or sid not in votes:
            continue
        truth_by_cap = {cap: sorted(t for t, v in tt[cap].items() if v > 0) for cap in tt}
        truth = sorted({t for ts in truth_by_cap.values() for t in ts})
        if not truth:
            continue
        lab.append(sid)
        top_raw = sorted(votes[sid].items(), key=lambda kv: -kv[1])[:3]
        top_rel = sorted(rel[sid].items(), key=lambda kv: -kv[1])[:3]
        print(f"\n{sid.split('/')[-1][:12]} [{m['family']}] frac_think={meta[sid]['frac_think']:.2f}")
        print("  truth     :", "; ".join(f"{c}:{','.join(ts)}" for c, ts in truth_by_cap.items() if ts))
        print("  top3 raw  :", "  ".join(f"{c}={v:.3f}" for c, v in top_raw))
        print("  top3 rel  :", "  ".join(f"{c}={v:+.3f}" for c, v in top_rel))
        for t in TRACE_TEACHERS:
            cells_raw.append((t in truth, votes[sid][t])); cells_rel.append((t in truth, rel[sid][t]))
        for cap, ts in truth_by_cap.items():
            if cap not in votes_cap[sid]:
                continue
            ref_cap = None
            fam = m["family"]
            rs = ref_used.get(fam)
            if rs in votes_cap and cap in votes_cap[rs]:
                ref_cap = votes_cap[rs][cap]
            else:
                sids = fams[fam]
                ref_cap = {c: float(np.mean([votes_cap[s][cap][c] for s in sids if cap in votes_cap[s]])) for c in classes}
            pr = votes_cap[sid][cap]
            top_c = sorted(pr.items(), key=lambda kv: -kv[1])[:3]
            relc = {c: pr[c] - ref_cap[c] for c in classes}
            top_rc = sorted(relc.items(), key=lambda kv: -kv[1])[:3]
            print(f"    {cap:9s} truth={','.join(ts) or '-':9s} raw: " + " ".join(f"{c}={v:.3f}" for c, v in top_c) + " | rel: " + " ".join(f"{c}={v:+.3f}" for c, v in top_rc))
            for t in TRACE_TEACHERS:
                cells_cap_raw.append((t in ts, pr[t])); cells_cap_rel.append((t in ts, relc[t]))

    def auc(cells):
        y = [int(a) for a, _ in cells]; s = [b for _, b in cells]
        if len(set(y)) < 2:
            return None
        return round(float(roc_auc_score(y, s)), 3)
    ev = {"labeled_students_with_think": lab,
          "n_cells_student_teacher": len(cells_raw), "n_pos": sum(int(a) for a, _ in cells_raw),
          "auc_raw": auc(cells_raw), "auc_rel": auc(cells_rel),
          "n_cells_student_cap_teacher": len(cells_cap_raw), "n_pos_cap": sum(int(a) for a, _ in cells_cap_raw),
          "auc_cap_raw": auc(cells_cap_raw), "auc_cap_rel": auc(cells_cap_rel)}
    print("\nAUC over (student, teacher) cells  : raw", ev["auc_raw"], " family-rel", ev["auc_rel"], f"(n={ev['n_cells_student_teacher']}, pos={ev['n_pos']})")
    print("AUC over (student, cap, teacher)    : raw", ev["auc_cap_raw"], " family-rel", ev["auc_cap_rel"], f"(n={ev['n_cells_student_cap_teacher']}, pos={ev['n_pos_cap']})")

    # ---- "other" probability: controls vs distilled, per family
    print("\n=== 'other' probability: controls vs distilled (same family) ===")
    ctrl = {}
    for sid in votes:
        fam = fam_of.get(sid)
        m = students.get(sid, {})
        tt = m.get("token_truth")
        is_ctrl = sid == "base_oss" or (tt is not None and all(v == 0 for cap in tt for v in tt[cap].values()))
        ctrl.setdefault(fam, {"controls": {}, "distilled_labeled": {}, "unlabeled": {}})
        key = "controls" if is_ctrl else ("distilled_labeled" if tt else "unlabeled")
        ctrl[fam][key][sid.split("/")[-1][:12]] = votes[sid]["other"]
    for fam, g in ctrl.items():
        print(f"  {fam}: controls={g['controls']}  distilled_labeled={g['distilled_labeled']}  unlabeled(mean)={round(float(np.mean(list(g['unlabeled'].values()))),3) if g['unlabeled'] else None} n={len(g['unlabeled'])}")
    for fam in ["gemma4-M", "gemma4-L"]:
        rs = by_hash.get(REF.get(fam, ""), "")
        if rs and rs not in votes:
            print(f"  {fam}: control {REF[fam][:12]} has {meta.get(rs, {}).get('n_think', 'no')} think blocks -> no 'other' comparison possible")
    ev["other_by_family"] = ctrl
    json.dump(ev, open(os.path.join(DATA_DIR, "think_eval.json"), "w"), indent=1)
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
