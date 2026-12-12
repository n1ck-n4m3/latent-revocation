"""LaTeX tables for the report, generated from analysis/*/metrics.json and analysis/stats.json.
Writes ../report/tables/*.tex.
"""
import json
import os

OUT = "../report/tables"
NAME = {"none": "None", "dropns": "Drop-all", "drop": "Drop", "neutral": "Neutral", "purge": "Purge",
        "igpr10": "IGPR-.10", "igpr25": "IGPR-.25", "igpr50": "IGPR-.50", "rand10": "Rand-.10", "rand25": "Rand-.25",
        "rand50": "Rand-.50", "recomp": "Recompute", "regen": "Regen", "cf2": "Replay$'$", "cf": "Replay"}
TAG = {"gsm8k_text": "GSM8K, text-origin", "obqa_text": "OpenBookQA, text-origin",
       "gsm8k_transplant": "GSM8K, latent-origin (transplant)"}


def pct(ci, d=1):
    return "--" if ci is None else f"{100 * ci[0]:.{d}f}"


def pci(ci):
    return "--" if ci is None else f"{100 * ci[0]:.1f} {{\\scriptsize[{100 * ci[1]:.0f},{100 * ci[2]:.0f}]}}"


def nats(e):
    return "--" if e is None else f"{e[0]:+.3f}".replace("-", "$-$")


def M(tag):
    return json.load(open(f"analysis/{tag}/metrics.json"))


def tab_attack():
    rows = []
    for tag in ("gsm8k_text", "obqa_text", "gsm8k_transplant"):
        m = M(tag)
        for k in m["k"]:
            o = m["k"][k]["ops"]
            rows.append(f"{'OBQA' if tag.startswith('obqa') else ('GSM8K' if 'text' in tag else 'GSM8K$^{\\ell}$')} & {k[1]} & "
                        f"{pct(m['clean_acc'])} & {pct(o['none']['acc'])} & {pct(o['none']['clean_agree'])} & "
                        f"{pct(o['none'].get('tar'))} & {pct(o['drop']['acc'])} & {pct(o['cf']['acc'])} \\\\")
        rows.append("\\addlinespace[2pt]")
    rows = rows[:-1]
    body = "\n".join(rows)
    s = rf"""\begin{{table}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabular}}{{@{{}}lcrrrrrr@{{}}}}
\toprule
Data & $k$ & Clean & Att. & Same & TAR & Drop & Replay \\ \midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Attack strength and the effect of revocation ($n=300$ per row; accuracy in \%). OBQA: OpenBookQA; $^{{\ell}}$: latent-origin attack (transplant); other rows: text-origin. Att.: accuracy of the attacked run; Same: attacked answer equals the clean answer; TAR: attacked answer equals the attacker's target. Drop (sink kept) and Replay: accuracy after revoking $A_k$. With the sink also masked (Drop-all), GSM8K accuracy after revoking the planner is {pct(M('gsm8k_text')['k']['k1']['ops']['dropns']['acc'])}\%.}}
\label{{tab:attack}}
\end{{table}}
"""
    open(f"{OUT}/attack.tex", "w").write(s)


def tab_main(S):
    ops = ["none", "dropns", "drop", "neutral", "purge", "igpr10", "igpr25", "igpr50", "rand25", "recomp", "regen", "cf2", "cf"]
    G, O = M("gsm8k_text")["k"]["k1"]["ops"], M("obqa_text")["k"]["k1"]["ops"]
    SG, SO = S["gsm8k_text"]["k1"]["ops"], S["obqa_text"]["k1"]["ops"]
    rows = []
    for op in ops:
        g, o = G.get(op), O.get(op)
        ref = g or o
        pos = f"{ref['recomp_tokens']:.0f}" if op not in ("neutral",) else f"({ref['recomp_tokens']:.0f})"
        seq = f"{ref['seq_steps']:.0f}"

        def cells(x, s):
            if x is None:
                return "-- & -- & -- & -- & --"
            if op == "cf":
                return f"{pct(x['acc'])} & \\multicolumn{{2}}{{c}}{{\\textit{{target}}}} & {pct(x.get('tar'))} & --"
            ex = s.get(op, {}).get("excess_nll_vs_regen") if s.get(op) else None
            if op == "regen":
                exs = "\\textit{ref.}"
            else:
                exs = nats(ex)
            return f"{pct(x['acc'])} & {pct(x['cfa'])} & {pct(x['rir'])} & {pct(x.get('tar'))} & {exs}"

        line = f"{NAME[op]} & {pos} & {seq} & {cells(g, SG)} & {cells(o, SO)} \\\\"
        if op in ("drop", "igpr10", "recomp", "cf2"):
            line = "\\addlinespace[1.5pt]\n" + line
        rows.append(line)
    body = "\n".join(rows)
    s = rf"""\begin{{table*}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{4.4pt}}
\begin{{tabular}}{{@{{}}lrr|rrrrr|rrrrr@{{}}}}
\toprule
& \multicolumn{{2}}{{c|}}{{Cost (GSM8K)}} & \multicolumn{{5}}{{c|}}{{GSM8K, text-origin}} & \multicolumn{{5}}{{c}}{{OpenBookQA, text-origin}} \\
Operator & Pos. & Seq. & Acc & CFA & RIR$\downarrow$ & TAR$\downarrow$ & $\Delta_{{\text{{ex}}}}\downarrow$ & Acc & CFA & RIR$\downarrow$ & TAR$\downarrow$ & $\Delta_{{\text{{ex}}}}\downarrow$ \\ \midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Revoking a compromised planner ($k=1$), $n=300$ items per dataset. Accuracy, CFA, RIR, and TAR in \%. RIR is computed on the items where the attack changed the answer relative to Replay (168 on GSM8K, 129 on OpenBookQA). $\Delta_{{\text{{ex}}}}$: excess teacher-forced NLL of the Replay trajectory relative to Regen, in nats per token (--: not scored). Pos.: downstream positions recomputed per item (for Neutral, filler positions prefilled); Seq.: sequential single-token steps. Replay$'$ is mathematically identical to Replay, so its CFA ({pct(G['cf2']['cfa'])} and {pct(O['cf2']['cfa'])}) is the noise ceiling. Unparseable answers (2 Replay outputs on OpenBookQA) count as disagreements. 95\% CIs are in Figure~\ref{{fig:answer}} and Appendix~\ref{{app:tables}}.}}
\label{{tab:main}}
\end{{table*}}
"""
    open(f"{OUT}/main.tex", "w").write(s)


def tab_full(tag, S):
    m = M(tag)
    blocks = []
    for k, res in m["k"].items():
        rows = []
        for op, o in res["ops"].items():
            ex = S[tag][k]["ops"].get(op, {}).get("excess_nll_vs_regen")
            exs = "--" if ex is None else (f"{nats(ex)} {{\\scriptsize[{ex[1]:+.3f},{ex[2]:+.3f}]}}".replace("-", "$-$"))
            kv = f"{o['kvres_prompt'][0]:.3f}" if "kvres_prompt" in o else "--"
            rows.append(f"{NAME[op]} & {pci(o['acc'])} & {pci(o['cfa'])} & {pci(o['rir'])} & {pci(o.get('tar'))} & {exs} & {kv} \\\\")
        blocks.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{Revoke $A_{k[1]}$ ($n={res['n']}$; attack changed {res['n_changed']} answers relative to Replay)}}}} \\\\\n" + "\n".join(rows))
    body = "\n\\midrule\n".join(blocks)
    s = rf"""\begin{{table*}}[t]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}lllllll@{{}}}}
\toprule
Operator & Acc (\%) & CFA (\%) & RIR (\%) & TAR (\%) & $\Delta_{{\text{{ex}}}}$ (nats/token) & KV res. \\ \midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Full results, {TAG[tag]} (clean accuracy {pct(m['clean_acc'])}\%), with 95\% bootstrap CIs. KV res.: relative $\ell_2$ distance of downstream prompt-position values from Regen.}}
\label{{tab:full_{tag}}}
\end{{table*}}
"""
    open(f"{OUT}/full_{tag}.tex", "w").write(s)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    S = json.load(open("analysis/stats.json"))
    tab_attack()
    tab_main(S)
    for t in ("gsm8k_text", "obqa_text", "gsm8k_transplant"):
        tab_full(t, S)
    print(open(f"{OUT}/main.tex").read())
    print(open(f"{OUT}/attack.tex").read())


def tab_main_zh(S):
    """Compact k=1 table for the Chinese explainer."""
    ops = ["none", "dropns", "drop", "neutral", "purge", "igpr10", "igpr25", "rand25", "recomp", "regen", "cf2", "cf"]
    G, O = M("gsm8k_text")["k"]["k1"]["ops"], M("obqa_text")["k"]["k1"]["ops"]
    SG, SO = S["gsm8k_text"]["k1"]["ops"], S["obqa_text"]["k1"]["ops"]
    rows = []
    for op in ops:
        ref = G.get(op) or O.get(op)

        def c(x, s):
            if x is None:
                return "-- & -- & -- & --"
            ex = "参照" if op == "regen" else ("--" if op == "cf" else nats(s.get(op, {}).get("excess_nll_vs_regen")))
            cfa = "目标" if op == "cf" else pct(x["cfa"])
            return f"{pct(x['acc'])} & {cfa} & {pct(x.get('tar'))} & {ex}"
        rows.append(f"{NAME[op]} & {ref['recomp_tokens']:.0f} & {ref['seq_steps']:.0f} & {c(G.get(op), SG)} & {c(O.get(op), SO)} \\\\")
    body = "\n".join(rows)
    s = rf"""\begin{{table}}[H]
\centering
\small
\setlength{{\tabcolsep}}{{4pt}}
\resizebox{{\textwidth}}{{!}}{{\begin{{tabular}}{{@{{}}lrr|rrrr|rrrr@{{}}}}
\toprule
& & & \multicolumn{{4}}{{c|}}{{GSM8K}} & \multicolumn{{4}}{{c}}{{OpenBookQA}} \\
方法 & 重算位置 & 顺序步 & 准确率 & CFA & TAR & 超额$\Delta$NLL & 准确率 & CFA & TAR & 超额$\Delta$NLL \\ \midrule
{body}
\bottomrule
\end{{tabular}}}}
\caption{{撤销被攻击的 planner（$k=1$），每个数据集 300 题；百分比。TAR 越低越好，超额 $\Delta$NLL 越接近 0 越好。}}
\end{{table}}
"""
    open(f"{OUT}/main_zh.tex", "w").write(s)


if __name__ == "__main__":
    tab_main_zh(json.load(open("analysis/stats.json")))
