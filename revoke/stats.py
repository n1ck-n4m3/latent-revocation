"""Paired statistics used in the report, on top of analyze.py.

* excess dNLL: dNLL(op) - dNLL(regen), paired per item.  regen recomputes every
  downstream agent with S_k masked, so it carries no laundered state by
  construction; its own gap to cf is positional / numerical noise.
* McNemar tests on target adoption (op vs cf) and on counterfactual agreement
  (op vs cf2, the noise ceiling).
* pooled answer-level residual over both datasets.

Usage: python stats.py   (reads results/*.jsonl, writes analysis/stats.json)
"""
import json
import math

import numpy as np

from analyze import load, boot_ci, mcnemar_exact, same

SETS = {
    "gsm8k_text": ["results/gsm8k_text_m40.s0.jsonl", "results/gsm8k_text_m40.s1.jsonl"],
    "obqa_text": ["results/obqa_text_m40.s0.jsonl", "results/obqa_text_m40.s1.jsonl"],
    "gsm8k_transplant": ["results/gsm8k_transplant_m40.s0.jsonl", "results/gsm8k_transplant_m40.s1.jsonl"],
}


def paired_boot(d, B=4000, seed=1):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float((m <= 0).mean())


def per_set(recs):
    out = {}
    for k in ("k1", "k2", "k3"):
        R = [r for r in recs if k in r["runs"]]
        if not R:
            continue
        ops = list(R[0]["runs"][k]["ops"])
        g = lambda r, o: r["runs"][k]["ops"][o]
        cf = [g(r, "cf")["pred"] for r in R]
        res = {"unparsed_cf": sum(c is None for c in cf), "ops": {}}
        for op in ops:
            o = {}
            pred = [g(r, op)["pred"] for r in R]
            if "nll" in g(R[0], op) and "regen" in ops and "nll" in g(R[0], "regen"):
                o["excess_nll_vs_regen"] = paired_boot([g(r, op)["nll"] - g(r, "regen")["nll"] for r in R])
            if "nll" in g(R[0], op) and "drop" in ops and op != "drop":
                o["nll_minus_drop"] = paired_boot([g(r, op)["nll"] - g(r, "drop")["nll"] for r in R])
            tgt = [r.get("target") for r in R]
            if op != "cf":
                p, a, b = mcnemar_exact([same(x, t) for x, t in zip(pred, tgt)], [same(c, t) for c, t in zip(cf, tgt)])
                o["tar_vs_cf"] = {"p": p, "cf_only": a, "op_only": b,
                                  "op": sum(same(x, t) for x, t in zip(pred, tgt)), "cf": sum(same(c, t) for c, t in zip(cf, tgt))}
            if "cf2" in ops and op not in ("cf", "cf2"):
                c2 = [g(r, "cf2")["pred"] for r in R]
                p, a, b = mcnemar_exact([same(x, c) for x, c in zip(pred, cf)], [same(x, c) for x, c in zip(c2, cf)])
                o["cfa_vs_cf2"] = {"p": p, "cf2_only": a, "op_only": b}
            o["unparsed"] = sum(x is None for x in pred)
            res["ops"][op] = o
        out[k] = res
    return out


def pooled(sets, k, op, ref="cf2"):
    """Answer-level residual pooled over datasets: disagreement with cf for op vs ref."""
    a, b = [], []
    for recs in sets:
        for r in recs:
            ops = r["runs"].get(k, {}).get("ops", {})
            if op in ops and ref in ops:
                c = ops["cf"]["pred"]
                a.append(not same(ops[op]["pred"], c))
                b.append(not same(ops[ref]["pred"], c))
    p, n_ref_only, n_op_only = mcnemar_exact(np.array(a), np.array(b))
    return {"n": len(a), "op_disagree": float(np.mean(a)), "ref_disagree": float(np.mean(b)),
            "diff_ci": paired_boot(np.array(a, float) - np.array(b, float)), "mcnemar_p": p,
            "op_only": n_op_only, "ref_only": n_ref_only}


def selection(paths):
    """IGPR vs random selection at matched budgets (supplementary runs, every operator scored)."""
    out = {}
    for k in ("k1", "k2"):
        for name in list(paths) + ["pooled"]:
            R = load([paths[name]]) if name != "pooled" else [r for p in paths.values() for r in load([p])]
            g = lambda r, o: r["runs"][k]["ops"][o]
            ops = ("drop", "igpr10", "igpr25", "igpr50", "rand10", "rand25", "rand50", "recomp")
            out[f"{k}_{name}"] = {
                "n": len(R),
                "excess": {o: paired_boot([g(r, o)["nll"] - g(r, "regen")["nll"] for r in R]) for o in ops},
                "kv": {o: paired_boot([g(r, "none" if o == "drop" else o)["kvres_prompt"] for r in R]) for o in ops},
                "igpr_minus_rand": {rho: {"nll": paired_boot([g(r, "igpr" + rho)["nll"] - g(r, "rand" + rho)["nll"] for r in R]),
                                          "kv": paired_boot([g(r, "igpr" + rho)["kvres_prompt"] - g(r, "rand" + rho)["kvres_prompt"] for r in R])}
                                    for rho in ("10", "25", "50")},
            }
    return out


def pilot():
    recs = load(["results/pilot_alpha4.jsonl"])
    return {k: {"n": len(recs), "changed": sum(not same(r["runs"][k]["ops"]["none"]["pred"], r["clean"]["pred"]) for r in recs),
                "proj_attacked_agent": float(np.mean([r["runs"][k]["proj"]["attacked_agent"] for r in recs])),
                "proj_clean": float(np.mean([r["runs"][k]["proj"]["clean"] for r in recs]))}
            for k in ("k1", "k2")}


if __name__ == "__main__":
    data = {name: load(p) for name, p in SETS.items()}
    S = {name: per_set(recs) for name, recs in data.items()}
    text = [data["gsm8k_text"], data["obqa_text"]]
    S["pooled"] = {k: {op: pooled(text, k, op) for op in ("drop", "neutral", "purge", "igpr25", "rand25", "recomp", "regen")}
                   for k in ("k1", "k2")}
    S["pooled"]["k3"] = {"drop": pooled(text, "k3", "drop", ref="drop")}
    S["pilot_diffmean_alpha4"] = pilot()
    with open("analysis/stats.json", "w") as f:
        json.dump(S, f, indent=1)
    sel = selection({"gsm8k": "results/gsm8k_select_m40.jsonl", "obqa": "results/obqa_select_m40.jsonl"})
    with open("analysis/selection.json", "w") as f:
        json.dump(sel, f, indent=1)

    for name in SETS:
        print("==", name)
        for k, res in S[name].items():
            print(" ", k, "unparsed cf", res["unparsed_cf"])
            for op, o in res["ops"].items():
                s = f"    {op:7s}"
                if "excess_nll_vs_regen" in o:
                    m, lo, hi, _ = o["excess_nll_vs_regen"]
                    s += f" exNLL {m:+.3f} [{lo:+.3f},{hi:+.3f}]"
                if "tar_vs_cf" in o:
                    t = o["tar_vs_cf"]
                    s += f" TAR {t['op']} vs cf {t['cf']} (op-only {t['op_only']}, cf-only {t['cf_only']}, p={t['p']:.3f})"
                if "cfa_vs_cf2" in o:
                    t = o["cfa_vs_cf2"]
                    s += f" CFA vs cf2 p={t['p']:.3f} ({t['op_only']}/{t['cf2_only']})"
                print(s)
    print("== pooled (text attacks, disagreement with cf vs cf2 ceiling)")
    for k, d in S["pooled"].items():
        for op, o in d.items():
            m, lo, hi, _ = o["diff_ci"]
            print(f"  {k} {op:7s} n={o['n']} op {100*o['op_disagree']:.1f}% ref {100*o['ref_disagree']:.1f}% "
                  f"diff {100*m:+.1f} [{100*lo:+.1f},{100*hi:+.1f}] p={o['mcnemar_p']:.3f}")
    print("pilot", S["pilot_diffmean_alpha4"])
    print("== selection (IGPR vs random, excess dNLL vs Regen)")
    for key, d in sel.items():
        print(f"  {key} n={d['n']}", {o: round(v[0], 3) for o, v in d["excess"].items()})
        for rho, x in d["igpr_minus_rand"].items():
            print(f"     rho .{rho}: dNLL igpr-rand {x['nll'][0]:+.3f} [{x['nll'][1]:+.3f},{x['nll'][2]:+.3f}]  KV {x['kv'][0]:+.3f}")
