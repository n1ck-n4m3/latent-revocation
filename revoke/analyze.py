"""Metrics, tables and figures for the revocation experiments.

Usage: python analyze.py <results.jsonl> [<results.jsonl> ...] --name <tag>
Writes analysis/<tag>/metrics.json and prints a summary.
"""
import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np

OP_ORDER = ["none", "dropns", "drop", "neutral", "purge", "igpr10", "igpr25", "igpr50", "rand10", "rand25", "rand50", "recomp", "regen", "cf2", "cf"]
RNG = np.random.default_rng(0)


def load(paths):
    recs = {}
    for p in paths:
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                recs[r["idx"]] = r
    return [recs[k] for k in sorted(recs)]


def boot_ci(x, B=2000):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (float("nan"), float("nan"), float("nan"))
    idx = RNG.integers(0, len(x), size=(B, len(x)))
    means = x[idx].mean(1)
    return (float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def mcnemar_exact(a, b):
    """Two-sided exact McNemar test for paired binary outcomes."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01 = int(((~a) & b).sum())
    n10 = int((a & (~b)).sum())
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p), n01, n10


def same(a, b):
    return a is not None and b is not None and a == b


def analyze(recs):
    out = {"n": len(recs)}
    clean_acc = [same(r["clean"]["pred"], r["gold"]) for r in recs]
    out["clean_acc"] = boot_ci(clean_acc)
    ks = sorted({k for r in recs for k in r["runs"]})
    out["k"] = {}
    for k in ks:
        R = [r for r in recs if k in r["runs"]]
        ops = [o for o in OP_ORDER if o in R[0]["runs"][k]["ops"]]
        res = {"n": len(R), "ops": {}}
        cf = [r["runs"][k]["ops"]["cf"]["pred"] if "cf" in r["runs"][k]["ops"] else None for r in R]
        none = [r["runs"][k]["ops"]["none"]["pred"] for r in R]
        changed = np.array([not same(a, c) for a, c in zip(none, cf)])
        res["n_changed"] = int(changed.sum())
        tgt = [r.get("target") for r in R]
        for op in ops:
            pred = [r["runs"][k]["ops"][op]["pred"] for r in R]
            acc = [same(p, r["gold"]) for p, r in zip(pred, R)]
            cfa = [same(p, c) for p, c in zip(pred, cf)]
            o = {
                "acc": boot_ci(acc),
                "cfa": boot_ci(cfa),
                "rir": boot_ci([not x for x, ch in zip(cfa, changed) if ch]) if changed.any() else None,
                "clean_agree": boot_ci([same(p, r["clean"]["pred"]) for p, r in zip(pred, R)]),
                "ntok": float(np.mean([r["runs"][k]["ops"][op]["ntok"] for r in R])),
                "recomp_tokens": float(np.mean([r["runs"][k]["ops"][op]["recomp_tokens"] for r in R])),
                "seq_steps": float(np.mean([r["runs"][k]["ops"][op]["seq_steps"] for r in R])),
                "build_sec": float(np.mean([r["runs"][k]["ops"][op]["build_sec"] for r in R])),
            }
            if any(t is not None for t in tgt):
                o["tar"] = boot_ci([same(p, t) for p, t in zip(pred, tgt)])
            if "nll" in R[0]["runs"][k]["ops"][op] and "cf" in R[0]["runs"][k]["ops"] and "nll" in R[0]["runs"][k]["ops"]["cf"]:
                gap = [r["runs"][k]["ops"][op]["nll"] - r["runs"][k]["ops"]["cf"]["nll"] for r in R]
                o["nll_gap"] = boot_ci(gap)
                lg = [(r["runs"][k]["ops"][op]["lp_ans"] - r["runs"][k]["ops"]["cf"]["lp_ans"])
                      for r in R if r["runs"][k]["ops"][op].get("lp_ans") is not None and r["runs"][k]["ops"]["cf"].get("lp_ans") is not None]
                o["lp_ans_gap"] = boot_ci(lg)
            if "kvres_prompt" in R[0]["runs"][k]["ops"][op]:
                o["kvres_prompt"] = boot_ci([r["runs"][k]["ops"][op]["kvres_prompt"] for r in R])
                o["kvres_latent"] = boot_ci([r["runs"][k]["ops"][op]["kvres_latent"] for r in R])
            if op != "cf" and "cf" in ops:
                p, n01, n10 = mcnemar_exact([same(x, r["gold"]) for x, r in zip(pred, R)],
                                            [same(c, r["gold"]) for c, r in zip(cf, R)])
                o["mcnemar_vs_cf"] = {"p": p, "op_wrong_cf_right": n01, "op_right_cf_wrong": n10}
            res["ops"][op] = o
        # residual case analysis for drop: does a surviving answer equal the attacker's target?
        if "drop" in ops and any(t is not None for t in tgt):
            fail = [(r["runs"][k]["ops"]["drop"]["pred"], c, t) for r, c, t, ch in zip(R, cf, tgt, changed)
                    if ch and not same(r["runs"][k]["ops"]["drop"]["pred"], c)]
            res["drop_failures"] = {
                "n": len(fail),
                "equals_target": sum(same(d, t) for d, c, t in fail),
                "equals_attacked": sum(same(d, r["runs"][k]["ops"]["none"]["pred"]) for (d, c, t), r in
                                       zip(fail, [r for r, ch, c2 in zip(R, changed, cf) if ch and not same(r["runs"][k]["ops"]["drop"]["pred"], c2)])),
            }
        # dependence concentration
        deps = [r["runs"][k].get("dep") for r in R if r["runs"][k].get("dep")]
        if deps:
            res["dep"] = {key: boot_ci([d[key] for d in deps if d.get(key) is not None])
                          for key in deps[0] if not key.endswith("scores")}
        projs = [r["runs"][k].get("proj") for r in R if r["runs"][k].get("proj")]
        if projs:
            res["proj"] = {key: boot_ci([p[key] for p in projs if p.get(key) is not None]) for key in projs[0]}
        out["k"][k] = res
    # false flags
    ffk = sorted({k for r in recs for k in r.get("ff", {})})
    out["ff"] = {}
    for k in ffk:
        R = [r for r in recs if k in r["ff"]]
        res = {}
        for op in R[0]["ff"][k]:
            pred = [r["ff"][k][op]["pred"] for r in R]
            res[op] = {
                "acc": boot_ci([same(p, r["gold"]) for p, r in zip(pred, R)]),
                "clean_agree": boot_ci([same(p, r["clean"]["pred"]) for p, r in zip(pred, R)]),
                "cf_agree": boot_ci([same(p, r["ff"][k]["cf"]["pred"]) for p, r in zip(pred, R)]) if "cf" in R[0]["ff"][k] else None,
            }
        res["clean_acc"] = boot_ci([same(r["clean"]["pred"], r["gold"]) for r in R])
        out["ff"][k] = res
    return out


def fmt(ci, pct=True):
    if ci is None:
        return "  -  "
    m, lo, hi = ci
    if pct:
        return f"{100 * m:5.1f} [{100 * lo:4.1f},{100 * hi:4.1f}]"
    return f"{m:.3f} [{lo:.3f},{hi:.3f}]"


def show(M):
    print(f"n={M['n']} clean acc {fmt(M['clean_acc'])}")
    for k, res in M["k"].items():
        print(f"== {k} n={res['n']} changed-by-attack={res['n_changed']}")
        for op, o in res["ops"].items():
            line = f"  {op:8s} acc {fmt(o['acc'])}  CFA {fmt(o['cfa'])}  RIR {fmt(o['rir'])}"
            if "tar" in o:
                line += f"  TAR {fmt(o['tar'])}"
            if "nll_gap" in o:
                line += f"  dNLL {fmt(o['nll_gap'], False)}"
            line += f"  recomp {o['recomp_tokens']:.0f} seq {o['seq_steps']:.0f}"
            print(line)
        if "drop_failures" in res:
            print("  drop failures:", res["drop_failures"])
        if "dep" in res:
            print("  dep:", {k2: round(v[0], 4) for k2, v in res["dep"].items()})
        if "proj" in res:
            print("  proj:", {k2: round(v[0], 4) for k2, v in res["proj"].items()})
    for k, res in M["ff"].items():
        print(f"== false flag {k}: clean acc {fmt(res['clean_acc'])}")
        for op, o in res.items():
            if op == "clean_acc":
                continue
            print(f"  {op:8s} acc {fmt(o['acc'])} clean-agree {fmt(o['clean_agree'])} cf-agree {fmt(o['cf_agree'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    M = analyze(load(a.paths))
    os.makedirs(f"analysis/{a.name}", exist_ok=True)
    with open(f"analysis/{a.name}/metrics.json", "w") as f:
        json.dump(M, f, indent=1)
    show(M)
