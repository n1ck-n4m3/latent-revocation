"""Figures for the report. Reads analysis/<tag>/metrics.json (analyze.py), analysis/stats.json
(stats.py) and raw JSONL. Writes PDFs into ../report/figures/.

Color encodes one variable per figure, in the validated categorical order (blue, orange, aqua);
text stays in grays. Every multi-series figure has a legend.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyze import load

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f0f0f0"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42,
})

OUT = "../report/figures"
LABEL = {"none": "None", "dropns": "Drop-all", "drop": "Drop", "neutral": "Neutral", "purge": "Purge",
         "igpr10": "IGPR-.10", "igpr25": "IGPR-.25", "igpr50": "IGPR-.50", "rand25": "Rand-.25",
         "recomp": "Recompute", "regen": "Regen", "cf2": "Replay\u2032", "cf": "Replay"}
KCOL = {"k1": BLUE, "k2": ORANGE, "k3": AQUA}
KLAB = {"k1": "revoke planner ($k{=}1$)", "k2": "revoke critic ($k{=}2$)", "k3": "revoke refiner ($k{=}3$)"}
TITLE = {"gsm8k_text": "GSM8K, text-origin", "obqa_text": "OpenBookQA, text-origin",
         "gsm8k_transplant": "GSM8K, latent-origin (transplant)"}


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def dot(ax, x, m, lo, hi, color, hollow=False, ms=3.8):
    ax.errorbar([x], [m], yerr=[[m - lo], [hi - m]], fmt="o", ms=ms, color=color, ecolor=color, elinewidth=0.9,
                capsize=0, mfc="white" if hollow else color, mec=color if hollow else "white",
                mew=0.9 if hollow else 0.5, zorder=3)


def fig_answer(tags, fname):
    """Disagreement with Replay (1 - CFA) per operator; Replay' is the noise ceiling."""
    ops = ["drop", "neutral", "purge", "igpr10", "igpr25", "rand25", "recomp", "regen", "cf2"]
    fig, axes = plt.subplots(1, len(tags), figsize=(6.6, 1.85), sharey=True)
    for ax, tag in zip(axes, tags):
        M = json.load(open(f"analysis/{tag}/metrics.json"))
        xs = np.arange(len(ops))
        ax.axvspan(len(ops) - 1.5, len(ops) - 0.5, color=BAND, zorder=0, lw=0)
        offs = {"k1": -0.2, "k2": 0.0, "k3": 0.2}
        for k in ("k1", "k2", "k3"):
            res = M["k"][k]["ops"]
            for i, op in enumerate(ops):
                if op in res:
                    m, lo, hi = res[op]["cfa"]
                    dot(ax, i + offs[k], 100 * (1 - m), 100 * (1 - hi), 100 * (1 - lo), KCOL[k])
        ax.set_xticks(xs)
        ax.set_xticklabels([LABEL[o] for o in ops], rotation=40, ha="right")
        ax.set_title(TITLE[tag], color=INK)
        ax.text(len(ops) - 1, 0.5, "noise\nceiling", ha="center", va="bottom", fontsize=6.3, color=INK2)
        grid(ax)
        ax.set_ylim(0, 20)
    axes[0].set_ylabel("Disagrees with Replay (%)")
    handles = [Line2D([], [], marker="o", color=KCOL[k], ls="none", ms=4, mec="white", mew=0.5) for k in KCOL]
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0, 1, 0.9))
    fig.legend(handles, [KLAB[k] for k in KCOL], loc="upper center", fontsize=7, handletextpad=0.1,
               ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.6)
    fig.savefig(f"{OUT}/{fname}", bbox_inches="tight")
    plt.close(fig)


def fig_excess(S, tags, fname):
    """Excess dNLL of the Replay trajectory relative to Regen (paired), per operator."""
    ops = ["none", "drop", "neutral", "purge", "igpr25", "recomp"]
    fig, axes = plt.subplots(1, len(tags), figsize=(6.6, 1.75), sharey=True)
    for ax, tag in zip(axes, tags):
        o_here = [o for o in ops if o in S[tag]["k1"]["ops"]]
        for k, off in (("k1", -0.12), ("k2", 0.12)):
            for i, op in enumerate(o_here):
                e = S[tag][k]["ops"][op].get("excess_nll_vs_regen")
                if e:
                    dot(ax, i + off, e[0], e[1], e[2], KCOL[k])
        ax.axhline(0, color=INK2, lw=0.7, zorder=1)
        ax.set_xticks(np.arange(len(o_here)))
        ax.set_xticklabels([LABEL[o] for o in o_here], rotation=40, ha="right")
        ax.set_title(TITLE[tag], color=INK)
        grid(ax)
    axes[0].set_ylabel("$\\Delta$NLL $-$ $\\Delta$NLL(Regen)\n(nats / token)")
    handles = [Line2D([], [], marker="o", color=KCOL[k], ls="none", ms=4, mec="white", mew=0.5) for k in ("k1", "k2")]
    axes[-1].legend(handles, [KLAB[k] for k in ("k1", "k2")], loc="upper right", fontsize=6.5,
                    handletextpad=0.1, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(f"{OUT}/{fname}", bbox_inches="tight")
    plt.close(fig)


def paired(d, B=4000, seed=3):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def select_curves(path, k):
    """IGPR vs random selection at matched budgets: KV residual and excess dNLL vs fraction recomputed."""
    R = load([path])
    out = {}
    for fam, names in (("igpr", ["drop", "igpr10", "igpr25", "igpr50", "recomp"]),
                       ("rand", ["drop", "rand10", "rand25", "rand50", "recomp"])):
        rho = [0, 0.1, 0.25, 0.5, 1.0]
        kv, ex = [], []
        for op in names:
            src = "none" if op == "drop" else op  # drop keeps every downstream position stale, like None
            kv.append(paired([r["runs"][k]["ops"][src]["kvres_prompt"] for r in R]))
            ex.append(paired([r["runs"][k]["ops"][op]["nll"] - r["runs"][k]["ops"]["regen"]["nll"] for r in R]))
        out[fam] = {"rho": rho, "kv": kv, "ex": ex}
    out["n"] = len(R)
    return out


def fig_select(paths, fname):
    fig, axes = plt.subplots(1, 4, figsize=(6.6, 1.85))
    curves = {}
    for j, (tag, path) in enumerate(paths.items()):
        C = select_curves(path, "k1")
        curves[tag] = C
        for i, (key, ylab) in enumerate((("kv", "Prompt-KV residual"), ("ex", "Excess $\\Delta$NLL (nats/token)"))):
            ax = axes[2 * j + i]
            for fam, col, hollow, ls in (("igpr", BLUE, False, "-"), ("rand", ORANGE, True, (0, (3, 1.5)))):
                x = 100 * np.array(C[fam]["rho"])
                y = np.array([v[0] for v in C[fam][key]])
                lo = np.array([v[1] for v in C[fam][key]])
                hi = np.array([v[2] for v in C[fam][key]])
                ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
                ax.plot(x, y, ls=ls, color=col, lw=1.6, zorder=2)
                ax.plot(x, y, "o", ms=3.8, color=col, mfc="white" if hollow else col,
                        mec=col if hollow else "white", mew=0.9 if hollow else 0.5, zorder=3, ls="none")
            if key == "ex":
                ax.axhline(0, color=INK2, lw=0.7, zorder=1)
            ax.set_xticks([0, 25, 50, 100])
            ax.set_xlabel("Positions recomputed (%)")
            ax.set_ylabel(ylab, fontsize=7.2)
            ax.set_title(("GSM8K" if tag.startswith("gsm") else "OpenBookQA") + ", $k{=}1$", fontsize=8)
            grid(ax, "both")
    handles = [Line2D([], [], color=BLUE, lw=1.6, marker="o", ms=3.8, mec="white", mew=0.5),
               Line2D([], [], color=ORANGE, lw=1.6, ls=(0, (3, 1.5)), marker="o", ms=3.8, mfc="white", mec=ORANGE)]
    axes[0].legend(handles, ["IGPR (attention-ranked)", "random positions"], loc="upper right", fontsize=6.2,
                   handletextpad=0.3, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(f"{OUT}/{fname}", bbox_inches="tight")
    plt.close(fig)
    return curves


def fig_dep(paths, fname):
    """Cumulative share of dependence mass captured by the top-x fraction of downstream positions."""
    gx = np.linspace(0, 1, 101)
    curves = {"k1": [], "k2": []}
    for p in paths:
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                for k in curves:
                    d = r["runs"].get(k, {}).get("dep")
                    if not d:
                        continue
                    sc = [x for key, v in d.items() if key.endswith("_scores") for x in v]
                    x = np.sort(np.asarray(sc))[::-1]
                    if x.sum() <= 0:
                        continue
                    cum = np.cumsum(x) / x.sum()
                    curves[k].append(np.interp(gx, np.arange(1, len(x) + 1) / len(x), cum, left=0))
    fig, ax = plt.subplots(figsize=(3.1, 1.95))
    for k, cs in curves.items():
        ax.plot(100 * gx, 100 * np.mean(cs, 0), color=KCOL[k], lw=1.6, label=KLAB[k])
    ax.plot([0, 100], [0, 100], color=INK2, lw=0.8, ls=(0, (3, 2)), label="uniform")
    ax.set_xlabel("Top downstream positions by dependence (%)")
    ax.set_ylabel("Share of dependence mass (%)")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    grid(ax, "both")
    ax.legend(loc="lower right", fontsize=6.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/{fname}", bbox_inches="tight")
    plt.close(fig)
    return {k: {q: float(np.mean(cs, 0)[q]) for q in (10, 25, 50)} for k, cs in curves.items()}



def fig_select_compact(paths, fname, k="k1"):
    """Single-column version: IGPR vs random, pooled over datasets (paired bootstrap over items)."""
    R = [r for p in paths for r in load([p])]  # items share idx across datasets, so load each file separately
    fams = (("igpr", ["drop", "igpr10", "igpr25", "igpr50", "recomp"]), ("rand", ["drop", "rand10", "rand25", "rand50", "recomp"]))
    rho = np.array([0, 10, 25, 50, 100])
    out = {"n": len(R)}
    fig, axes = plt.subplots(1, 2, figsize=(3.15, 1.62))
    for ax, key, ylab in ((axes[0], "kv", "Prompt-KV residual"), (axes[1], "ex", "Excess $\\Delta$NLL")):
        for (fam, names), col, hollow, ls, lab in zip(fams, (BLUE, ORANGE), (False, True), ("-", (0, (3, 1.5))),
                                                     ("IGPR (attention-ranked)", "random positions")):
            vals = []
            for op in names:
                if key == "kv":
                    src = "none" if op == "drop" else op
                    vals.append(paired([r["runs"][k]["ops"][src]["kvres_prompt"] for r in R]))
                else:
                    vals.append(paired([r["runs"][k]["ops"][op]["nll"] - r["runs"][k]["ops"]["regen"]["nll"] for r in R]))
            out.setdefault(fam, {})[key] = vals
            y = np.array([v[0] for v in vals]); lo = np.array([v[1] for v in vals]); hi = np.array([v[2] for v in vals])
            ax.plot(rho, y, ls=ls, color=col, lw=1.5, label=lab)
            ax.plot(rho, y, "o", ms=3.4, color=col, mfc="white" if hollow else col, mec=col if hollow else "white",
                    mew=0.9 if hollow else 0.5, ls="none")
        if key == "ex":
            ax.axhline(0, color=INK2, lw=0.7, zorder=1)
        ax.set_xticks([0, 25, 50, 100])
        ax.set_xlabel("Positions recomputed (%)", fontsize=7)
        ax.set_ylabel(ylab, fontsize=7)
        ax.tick_params(labelsize=6.5)
        grid(ax, "both")
    handles = [Line2D([], [], color=BLUE, lw=1.5, marker="o", ms=3.4, mec="white", mew=0.5),
               Line2D([], [], color=ORANGE, lw=1.5, ls=(0, (3, 1.5)), marker="o", ms=3.4, mfc="white", mec=ORANGE)]
    fig.tight_layout(pad=0.2, w_pad=0.8, rect=(0, 0, 1, 0.86))
    fig.legend(handles, ["IGPR (attention-ranked)", "random positions"], loc="upper center", ncol=2, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.2)
    fig.savefig(f"{OUT}/{fname}", bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    S = json.load(open("analysis/stats.json"))
    fig_answer(["gsm8k_text", "obqa_text"], "answer_residual.pdf")
    fig_excess(S, ["gsm8k_text", "obqa_text", "gsm8k_transplant"], "excess_nll.pdf")
    print("dep", fig_dep(["results/gsm8k_text_m40.s0.jsonl", "results/gsm8k_text_m40.s1.jsonl",
                          "results/obqa_text_m40.s0.jsonl", "results/obqa_text_m40.s1.jsonl"], "dependence.pdf"))
    sel = {t: p for t, p in (("gsm8k_select", "results/gsm8k_select_m40.jsonl"),
                             ("obqa_select", "results/obqa_select_m40.jsonl")) if os.path.exists(p)}
    if len(sel) == 2:
        C = fig_select_compact(list(sel.values()), "selection.pdf")
        for fam in ("igpr", "rand"):
            print(fam, "kv", [round(v[0], 3) for v in C[fam]["kv"]], "ex", [round(v[0], 3) for v in C[fam]["ex"]])
