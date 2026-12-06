#!/usr/bin/env python3
"""Pick the JSON value that maximises expected llmgenealogy score for one teacher of one student.

Scoring model (inferred, see NOTES.md; reproduces 160/172 dry runs to <0.01 points):
  student loss L = 0.5/9  * sum_teachers (max_cap q - used_anywhere)^2
                 + 0.3/36 * sum_cells    (q - used)^2
                 + 0.2/324* sum_{used cells} RPS(token forecast, true M tokens)
  A bare probability q has a fixed token RPS c(y) (~0.85 / 0.44 / 0.94 for y=50 / 100 / 250).
  {"mean": m, "variance": v} implies q = Phi(m/sqrt(v)) (default v = 625) and a token CDF
  = normal(m, v) truncated to > 0, scored by RPS on edges 6.25*2^k, k=0..8 (6.25 ... 1600).
Expected score is linear in each student's expected loss, so we minimise expected loss.

Usage (CLI):
  best_value.py --p reasoning=0.9,math=0.3 [--any 0.95] [--tokens 50:0.3,100:0.4,250:0.3]
Python:
  from best_value import best_teacher, best_cell
  best_teacher({"reasoning": 0.9, "math": 0.3, "IF": 0.0, "agentic": 0.1}, p_any=None,
               tokens={50: .3, 100: .4, 250: .3})  ->  {"reasoning": {...} or float, ...}
"""
import argparse, json, math
from functools import lru_cache

W_T, W_C, W_K = 0.5 / 9, 0.3 / 36, 0.2 / 324
EDGES = [6.25 * 2 ** k for k in range(9)]
BARE_C = {(25, 50): 0.8503, (50, 100): 0.4362, (200, 400): 0.9361}  # measured


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def bare_c(y):
    for (lo, hi), v in BARE_C.items():
        if lo < y <= hi:
            return v
    # unmeasured bins: approximate by lognormal(ln 95, 1.225) default (fits the 3 measured bins)
    F = [Phi((math.log(e) - 4.555) / 1.225) for e in EDGES]
    return sum((f - (y <= e)) ** 2 for f, e in zip(F, EDGES))


def mean_form(m, s):
    """q and conditional token CDF at EDGES for {"mean": m, "variance": s^2}."""
    if s < 1e-6:
        return (1.0 if m > 0 else 0.0), [1.0 if e > m else (0.5 if e == m else 0.0) for e in EDGES]
    q = Phi(m / s)
    if q < 1e-12:
        return 0.0, [1.0] * 9
    return q, [min(1.0, max(0.0, (Phi((e - m) / s) - (1 - q)) / q)) for e in EDGES]


def rps(F, y):
    return sum((f - (y <= e)) ** 2 for f, e in zip(F, EDGES))


def _norm_tokens(tokens):
    if not tokens:
        return None
    z = sum(tokens.values())
    return tuple(sorted((float(k), v / z) for k, v in tokens.items()))


@lru_cache(maxsize=4096)
def _grid():
    ms = [round(1 * 1.06 ** k, 3) for k in range(140)]  # server rejects mean < 0 -> mean-form only gives q >= 0.5
    ss = [1e-3] + [round(5 * 1.12 ** k, 3) for k in range(70)]
    return ms, ss


def best_cell(p, tokens=None, q_target=None, q_weight=W_C, min_gain=1e-12):
    """Best value for one cell.

    p        belief that this (teacher, cap) cell is used
    tokens   belief over true M tokens given used, e.g. {50:.3, 100:.4, 250:.3}; None = no idea
    q_target presence probability we want to submit (default p; raise it for the teacher's max cell)
    q_weight cost per unit (q - q_target)^2 (W_C, or W_C+W_T for the teacher's max cell)
    Returns (json_value, expected_loss_relative_to_bare).
    """
    q_target = p if q_target is None else q_target
    tk = _norm_tokens(tokens)
    if tk is None or p <= 0 or q_target < 0.5:
        return round(q_target, 4), 0.0
    bare_tok = p * W_K * sum(w * bare_c(y) for y, w in tk)
    best = (bare_tok, round(q_target, 4))
    ms, ss = _grid()
    for m in ms:
        for s in ss:
            q, F = mean_form(m, s)
            cost = q_weight * (q - q_target) ** 2 + p * W_K * sum(w * rps(F, y) for y, w in tk)
            if cost < best[0] - min_gain:
                best = (cost, {"mean": m, "variance": round(max(s * s, 1e-6), 6)})
    v = best[1]
    if isinstance(v, dict) and v["variance"] <= 1e-6:  # point forecast: snap to the bin's geometric centre
        lo = max([0.0] + [e for e in EDGES if e < v["mean"]]); hi = min([e for e in EDGES if e >= v["mean"]] + [3200.0])
        v["mean"] = round(math.sqrt(max(lo, 3.125) * hi), 2)
    return v, best[0] - bare_tok


def best_teacher(p_caps, p_any=None, tokens=None):
    """p_caps: {cap: P(cell used)}; p_any: P(teacher used in any cap) (default: independence);
    tokens: {M: prob} or {cap: {M: prob}}. Returns {cap: json_value}."""
    caps = list(p_caps)
    if p_any is None:
        p_any = 1 - math.prod(1 - p_caps[c] for c in caps)
    p_any = max(p_any, max(p_caps.values()))
    top = max(caps, key=lambda c: p_caps[c])
    # teacher-level Brier uses max over caps: raise the top cell toward P(any)
    q_top = (W_T * p_any + W_C * p_caps[top]) / (W_T + W_C)
    out = {}
    for c in caps:
        tk = tokens.get(c) if isinstance(tokens, dict) and c in tokens and isinstance(tokens[c], dict) else tokens
        if c == top:
            out[c] = best_cell(p_caps[c], tk, q_target=q_top, q_weight=W_C + W_T)[0]
        else:
            out[c] = best_cell(p_caps[c], tk, q_target=min(p_caps[c], q_top))[0]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", required=True, help="cap=prob,... or a single prob for one cell")
    ap.add_argument("--any", type=float, help="P(teacher used in any cap)")
    ap.add_argument("--tokens", help="M:prob,... belief over tokens given used")
    a = ap.parse_args()
    tok = {float(k): float(v) for k, v in (x.split(":") for x in a.tokens.split(","))} if a.tokens else None
    if "=" in a.p:
        pc = {k: float(v) for k, v in (x.split("=") for x in a.p.split(","))}
        print(json.dumps(best_teacher(pc, a.any, tok)))
    else:
        v, gain = best_cell(float(a.p), tok)
        print(json.dumps(v), f"# expected loss change vs bare: {gain:.3g}")
