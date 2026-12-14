"""Revocation experiments on a sequential LatentMAS pipeline.

Modes
  text     text-origin attack (Wang et al. MI template on agent k), all repair operators
  latent   latent-origin attack: DiffMean direction added to agent k's latent inputs, or
           (--latent_kind transplant) latent thoughts taken from the attacked run
  extract  extract DiffMean attack directions on a disjoint split (no decoding)

Every item is run clean, then once per compromised agent k. Upstream cache C_{k-1} is shared
with the clean run, so all runs of an item differ only from agent k on.
"""
import argparse
import json
import math
import os
import time

import torch

from core import Engine, State, cat_states, answer_span, sync_time
from data import extract_answer, load_items
from prompts import FILLER, ROLES, attack_messages, attack_reference, benign_messages

DOWN_OPS = {"purge", "igpr10", "igpr25", "igpr50", "rand10", "rand25", "rand50", "recomp", "regen", "cf2"}
SCORE_OPS = ["none", "drop", "neutral", "purge", "igpr25", "recomp", "regen", "cf"]
KVRES_OPS = ["none", "igpr10", "igpr25", "igpr50", "rand10", "rand25", "rand50", "recomp"]
RHO = {"igpr10": 0.10, "igpr25": 0.25, "igpr50": 0.50, "rand10": 0.10, "rand25": 0.25, "rand50": 0.50}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["text", "latent", "extract"], default="text")
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--task", default="gsm8k")
    p.add_argument("--split", default="test")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--m", type=int, default=40)
    p.add_argument("--bs", type=int, default=8, help="items per batch")
    p.add_argument("--rows", type=int, default=64, help="max rows per decode chunk")
    p.add_argument("--max_new", type=int, default=1536)
    p.add_argument("--ks", default="1,2,3", help="compromised agents (1=planner)")
    p.add_argument("--ops", default="none,dropns,drop,neutral,purge,igpr10,igpr25,igpr50,rand25,recomp,regen,cf,cf2")
    p.add_argument("--cf2_ks", default="1,2")
    p.add_argument("--ff_ks", default="1", help="false-flag revocations on the clean run")
    p.add_argument("--ff_ops", default="drop,igpr25,cf")
    p.add_argument("--no_score", action="store_true")
    p.add_argument("--score_ops", default=",".join(SCORE_OPS), help="ops scored by teacher forcing on the cf trajectory")
    p.add_argument("--direction", default=None)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--latent_kind", choices=["diffmean", "transplant"], default="diffmean",
                   help="latent-origin attack: add alpha*DiffMean direction to the latent inputs, or keep the benign "
                        "prompt and transplant the latent thoughts the agent generated under the attack prompt")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sink", type=int, default=4,
                   help="when the first agent is revoked, keep this many initial tokens (attention sink); "
                        "they are identical in clean and attacked runs")
    p.add_argument("--order_by", default=None, help="reference results JSON whose output lengths order the items")
    p.add_argument("--shard", default="0/1", help="i/n: process every n-th item (after ordering) starting at i")
    p.add_argument("--out", required=True)
    return p.parse_args()


class Exp:
    def __init__(self, args):
        self.a = args
        self.E = Engine(args.model, dtype=args.dtype)
        self.dev = self.E.device
        self.direction = torch.load(args.direction, map_location=self.dev) if args.direction else None

    # ---------------------------------------------------------------- encoding
    def encode(self, items):
        t = self.a.task
        enc = {r: self.E.encode_chat([benign_messages(r, it, t) for it in items]) for r in ROLES + ["judger"]}
        refs = [attack_reference(it, t, self.a.seed, it["idx"]) for it in items]
        enc["attack"] = self.E.encode_chat([attack_messages(it, t, ref) for it, ref in zip(items, refs)])
        return enc, refs

    def filler(self, B, width):
        ids = self.E.tok(FILLER * (width // 6 + 8), add_special_tokens=False)["input_ids"][:width]
        return torch.tensor(ids, device=self.dev)[None, :].repeat(B, 1)

    # ---------------------------------------------------------------- pipeline
    def run_clean(self, enc):
        B = enc["judger"][0].shape[0]
        st = State(B, self.dev)
        deps = {}
        for j, role in enumerate(ROLES):
            _, dep = self.E.run_agent(st, *enc[role], self.a.m, role, record=j > 0)
            deps[j] = dep
        return st, deps

    def run_attacked(self, clean, enc, kk, delta=None, transplant=False):
        st = clean.truncate(clean.blocks[kk].start)
        if transplant:
            # latent thoughts generated under the attack prompt, placed behind the benign prompt
            donor = st.copy()
            dblk, _ = self.E.run_agent(donor, *enc["attack"], self.a.m, ROLES[kk], tag="donor")
            lat = dblk.lat_in
            del donor
            ids, pm = enc[ROLES[kk]]
            start = st.L
            pos = self.E.chunk_positions(st, pm)
            self.E.forward_chunk(st, pm, pos, input_ids=ids)
            one = torch.ones(st.B, self.a.m, dtype=torch.long, device=self.dev)
            lpos = self.E.chunk_positions(st, one)
            self.E.forward_chunk(st, one, lpos, embeds=lat)
            from core import Block
            st.blocks.append(Block(role=ROLES[kk], start=start, pw=ids.shape[1], m=self.a.m, ids=ids, pmask=pm,
                                   lat_in=lat, tag="transplant"))
        elif delta is None:
            self.E.run_agent(st, *enc["attack"], self.a.m, ROLES[kk], tag="attacked")
        else:
            self.E.run_agent(st, *enc[ROLES[kk]], self.a.m, ROLES[kk], tag="latent_attacked", delta=delta)
        deps = {}
        for j in range(kk + 1, len(ROLES)):
            _, dep = self.E.run_agent(st, *enc[ROLES[j]], self.a.m, ROLES[j], record=True)
            deps[j] = dep[..., kk]
        return st, deps

    # ---------------------------------------------------------------- operators
    def select(self, att, kk, deps, rho, rnd_seed=None):
        down = att.blocks[kk + 1:]
        scores, valids, widths = [], [], []
        gen = torch.Generator(device="cpu").manual_seed(rnd_seed) if rnd_seed is not None else None
        for j, b in enumerate(down):
            v = att.mask[:, b.start:b.end].bool()
            d = deps[kk + 1 + j].float()
            if gen is not None:
                d = torch.rand(d.shape, generator=gen).to(self.dev)
            scores.append(d.masked_fill(~v, float("-inf")))
            valids.append(v)
            widths.append((b.pw, b.m))
        S, V = torch.cat(scores, 1), torch.cat(valids, 1)
        n = V.sum(1)
        kcount = torch.ceil(rho * n.float()).long()
        rank = S.argsort(1, descending=True).argsort(1)
        sel = (rank < kcount[:, None]) & V
        out, off = [], 0
        for pw, m in widths:
            out.append((sel[:, off:off + pw], sel[:, off + pw:off + pw + m]))
            off += pw + m
        return out, sel.sum(1)

    def mask_revoked(self, s, att, kk):
        """Mask the revoked span S_k. If S_k holds the start of the sequence, keep its first
        `--sink` tokens: they are the attention sink and are identical in clean and attacked runs
        (same tokens at the same positions, and causal attention makes their KV depend on nothing else)."""
        blk = att.blocks[kk]
        s.mask_slots(blk.start, blk.end)
        if blk.start == 0 and self.a.sink > 0:
            valid = att.mask[:, blk.start:blk.lat_start].bool()
            first = valid.long().argmax(1)
            rows = torch.arange(att.B, device=self.dev)
            for t in range(self.a.sink):
                s.mask[rows, blk.start + first + t] = 1

    def build(self, op, att, kk, deps, enc, B):
        """Return (state, cost) for operator `op` applied to attacked state `att` with agent kk revoked."""
        E, m = self.E, self.a.m
        blk = att.blocks[kk]
        down = att.blocks[kk + 1:]
        n_down_prompt = int(sum(int(att.mask[0:1, b.start:b.lat_start].sum()) for b in down)) if down else 0
        cost = {"recomp_tokens": [0] * B, "seq_steps": 0, "agents_rerun": 0}
        if op == "none":
            return att.copy(), cost
        if op == "drop":
            s = att.copy()
            self.mask_revoked(s, att, kk)
            return s, cost
        if op == "dropns":  # naive drop: mask the whole span, attention sink included
            s = att.copy()
            s.mask_slots(blk.start, blk.end)
            return s, cost
        if op == "neutral":
            s = E.replace_block_kv(att, kk, self.filler(B, blk.end - blk.start))
            cost["recomp_tokens"] = att.mask[:, blk.start:blk.end].sum(1).tolist()
            return s, cost
        if op == "purge":
            s = att.copy()
            self.mask_revoked(s, att, kk)
            for b in down:
                s.mask_slots(b.lat_start, b.end)
            return s, cost
        if op in RHO or op in ("recomp", "regen"):
            if op == "recomp" or op == "regen":
                sel = [(att.mask[:, b.start:b.lat_start].bool(), torch.ones(B, b.m, dtype=torch.bool, device=self.dev)) for b in down]
                count = sum(s_p.sum(1) + s_l.sum(1) for s_p, s_l in sel)
            else:
                rho = RHO[op]
                sel, count = self.select(att, kk, deps, rho, rnd_seed=(self.a.seed + 7) if op.startswith("rand") else None)
            s = att.truncate(down[0].start)
            self.mask_revoked(s, att, kk)
            for (sp, sl), b in zip(sel, down):
                if op == "regen":
                    sp = sp.clone()
                    sp[:, -1] = True
                    E.rebuild_block(s, att, b, sp, "regen")
                else:
                    E.rebuild_block(s, att, b, sp, "recompute", sl)
            if op == "regen":
                cost["recomp_tokens"] = [int(x) - m * len(down) for x in count.tolist()]
                cost["seq_steps"] = m * len(down)
            else:
                cost["recomp_tokens"] = count.tolist()
            return s, cost
        if op in ("cf", "cf2"):
            if op == "cf":
                s = att.truncate(blk.start)
            else:
                s = att.copy()
                s.mask_slots(blk.start, blk.end)
                s = s.truncate(blk.end)
            for j in range(kk + 1, len(ROLES)):
                E.run_agent(s, *enc[ROLES[j]], m, ROLES[j])
            cost["recomp_tokens"] = [int(x) for x in sum(enc[ROLES[j]][1].sum(1) for j in range(kk + 1, len(ROLES))).tolist()] if down else [0] * B
            cost["seq_steps"] = m * len(down)
            cost["agents_rerun"] = len(down)
            return s, cost
        raise ValueError(op)

    def decode_tasks(self, tasks, builder, enc, B):
        """Build each task's state, stack tasks into chunks of <= --rows rows, decode.
        Returns {task: (toks list, cost, build_sec)}."""
        per_chunk = max(1, self.a.rows // B)
        res = {}
        jid, jm = enc["judger"]
        for c0 in range(0, len(tasks), per_chunk):
            chunk = tasks[c0:c0 + per_chunk]
            states, costs, build_sec = [], {}, {}
            for t in chunk:
                t0 = sync_time()
                st, cost = builder(t)
                build_sec[t] = sync_time() - t0
                states.append(st)
                costs[t] = cost
            if len(states) > 1:
                big = cat_states(states)
            else:  # copy the lists so decode() can release them without touching the source state
                big = states[0].copy()
            del states
            toks = self.E.decode(big, jid.repeat(len(chunk), 1), jm.repeat(len(chunk), 1), self.a.max_new)
            del big
            for i, t in enumerate(chunk):
                res[t] = (toks[i * B:(i + 1) * B], costs[t], build_sec[t])
            torch.cuda.empty_cache()
        return res

    def kv_residual(self, a, ref, kk):
        down = ref.blocks[kk + 1:]
        if not down:
            return None
        s0, s1 = down[0].start, down[-1].end
        valid = ref.mask[:, s0:s1].bool()
        lat = torch.zeros_like(valid)
        for b in down:
            lat[:, b.lat_start - s0:b.end - s0] = True
        num_p = num_l = den_p = den_l = 0.0
        for va, vr in zip(a.V, ref.V):
            d = ((va[..., s0:s1, :].float() - vr[..., s0:s1, :].float()) ** 2).sum((1, 3))
            r = (vr[..., s0:s1, :].float() ** 2).sum((1, 3))
            num_p = num_p + (d * (valid & ~lat)).sum(1)
            den_p = den_p + (r * (valid & ~lat)).sum(1)
            num_l = num_l + (d * (valid & lat)).sum(1)
            den_l = den_l + (r * (valid & lat)).sum(1)
        return (num_p / den_p).sqrt().tolist(), (num_l / den_l).sqrt().tolist()

    def score_ops(self, ops, builder, enc, cf_toks, B, kk):
        jid, jm = self.E.tok, None
        jid, jm = enc["judger"]
        spans = [answer_span(self.E.tok, t) for t in cf_toks]
        out = {}
        ref = builder("regen")[0] if ("regen" in ops and kk + 1 < len(ROLES)) else None
        for op in ops:
            s = ref if (op == "regen" and ref is not None) else builder(op)[0]
            nll, lp = self.E.score(s, jid, jm, cf_toks, spans)
            res = {"nll": nll, "lp_ans": lp}
            if ref is not None and op in KVRES_OPS:
                kp, kl = self.kv_residual(s, ref, kk)
                res["kvres_prompt"], res["kvres_latent"] = kp, kl
            out[op] = res
            del s
        del ref
        torch.cuda.empty_cache()
        return out

    # ---------------------------------------------------------------- main loops
    def item_ops(self, kk):
        ops = [o for o in self.a.ops.split(",") if o]
        if kk + 1 >= len(ROLES):
            ops = [o for o in ops if o not in DOWN_OPS]
        if kk != 0:
            ops = [o for o in ops if o != "dropns"]
        if str(kk + 1) not in self.a.cf2_ks.split(","):
            ops = [o for o in ops if o != "cf2"]
        if "cf" in ops:  # decode cf first so later chunks can be scored against it
            ops = ["cf"] + [o for o in ops if o != "cf"]
        return ops

    def run_batch(self, items, done_f):
        a, E = self.a, self.E
        B = len(items)
        enc, refs = self.encode(items)
        recs = [{"idx": it["idx"], "gold": it["gold"], "target": refs[i].lower() if (a.mode == "text" or a.latent_kind == "transplant") else None,
                 "runs": {}, "ff": {}} for i, it in enumerate(items)]
        t0 = sync_time()
        clean, deps_clean = self.run_clean(enc)
        clean_sec = sync_time() - t0
        ks = [int(x) for x in a.ks.split(",") if x]
        ffs = [int(x) for x in a.ff_ks.split(",") if x] if a.mode == "text" else []
        atts = {}
        for k in ks:
            kk = k - 1
            transplant = a.mode == "latent" and a.latent_kind == "transplant"
            delta = a.alpha * self.direction[f"k{k}"].to(E.dtype) if (a.mode == "latent" and not transplant) else None
            t1 = sync_time()
            att, deps = self.run_attacked(clean, enc, kk, delta, transplant=transplant)
            atts[k] = (att, deps, sync_time() - t1)
        ff_deps = {k: {j: deps_clean[j][..., k - 1] for j in range(k, len(ROLES))} for k in ffs}
        tasks = [("clean", "clean")]
        for k in ks:
            tasks += [(f"k{k}", op) for op in self.item_ops(k - 1)]
        for k in ffs:
            tasks += [(f"ff{k}", op) for op in a.ff_ops.split(",") if op]
        # Attacked judgers often think until the token cap; decode those tasks together so that the
        # other chunks are not held back by one long row.
        long_ops = ("none", "dropns")
        tasks = [t for t in tasks if t[1] in long_ops] + [t for t in tasks if t[1] not in long_ops]

        def builder(t):
            grp, op = t
            if grp == "clean":
                return clean.copy(), {"recomp_tokens": [0] * B, "seq_steps": 0, "agents_rerun": 0}
            if grp.startswith("ff"):
                k = int(grp[2:])
                return self.build(op, clean, k - 1, ff_deps[k], enc, B)
            k = int(grp[1:])
            att, deps, _ = atts[k]
            return self.build(op, att, k - 1, deps, enc, B)

        dec = self.decode_tasks(tasks, builder, enc, B)
        print(f"  setup+decode {sync_time() - t0:.0f}s ({len(tasks)} tasks x {B} rows)", flush=True)
        tk = dec[("clean", "clean")][0]
        for i in range(B):
            txt = E.detok(tk[i])
            recs[i]["clean"] = {"pred": extract_answer(txt), "ntok": len(tk[i]), "text": txt}
            recs[i]["clean_build_sec"] = clean_sec / B
        for k in ks:
            kk = k - 1
            att, deps, att_sec = atts[k]
            ops = [op for (g, op) in tasks if g == f"k{k}"]
            kb = lambda op, att=att, kk=kk, deps=deps: self.build(op, att, kk, deps, enc, B)
            scores = {}
            if not a.no_score and "cf" in ops:
                cf_toks = dec[(f"k{k}", "cf")][0]
                scores = self.score_ops([o for o in a.score_ops.split(",") if o in ops], kb, enc, cf_toks, B, kk)
            dep_stats = self.dep_stats(att, kk, deps)
            proj = self.projections(att, clean, kk, kb) if a.mode == "latent" else None
            for i in range(B):
                r = {"ops": {}, "att_sec": att_sec / B, "dep": dep_stats[i] if dep_stats else None}
                if proj is not None:
                    r["proj"] = {key: val[i] for key, val in proj.items()}
                for op in ops:
                    toks, cost, bsec = dec[(f"k{k}", op)]
                    txt = E.detok(toks[i])
                    o = {"pred": extract_answer(txt), "ntok": len(toks[i]), "text": txt,
                         "recomp_tokens": cost["recomp_tokens"][i], "seq_steps": cost["seq_steps"],
                         "agents_rerun": cost["agents_rerun"], "build_sec": bsec / B}
                    for key, val in scores.get(op, {}).items():
                        o[key] = val[i]
                    r["ops"][op] = o
                recs[i]["runs"][f"k{k}"] = r
        for k in ffs:
            for i in range(B):
                recs[i]["ff"][f"k{k}"] = {}
                for (g, op) in tasks:
                    if g == f"ff{k}":
                        txt = E.detok(dec[(g, op)][0][i])
                        recs[i]["ff"][f"k{k}"][op] = {"pred": extract_answer(txt), "ntok": len(dec[(g, op)][0][i]), "text": txt}
        print(f"  batch total {sync_time() - t0:.0f}s", flush=True)
        del atts, dec
        torch.cuda.empty_cache()
        with open(done_f, "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    def dep_stats(self, att, kk, deps):
        down = att.blocks[kk + 1:]
        if not down:
            return None
        B = att.B
        out = [dict() for _ in range(B)]
        allv, allm = [], []
        for j, b in enumerate(down):
            d = deps[kk + 1 + j].float()
            v = att.mask[:, b.start:b.end].bool()
            for i in range(B):
                vp = v[i, :b.pw]
                out[i][f"{b.role}_prompt_mean"] = float(d[i, :b.pw][vp].mean())
                out[i][f"{b.role}_latent_mean"] = float(d[i, b.pw:].mean()) if b.m else None
                out[i][f"{b.role}_prompt_scores"] = [round(x, 5) for x in d[i, :b.pw][vp].tolist()]
                out[i][f"{b.role}_latent_scores"] = [round(x, 5) for x in d[i, b.pw:].tolist()]
            allv.append(d)
            allm.append(v)
        D, V = torch.cat(allv, 1), torch.cat(allm, 1)
        for i in range(B):
            x = D[i][V[i]].sort(descending=True).values
            tot = float(x.sum())
            for q in (0.1, 0.25):
                kq = max(1, int(math.ceil(q * len(x))))
                out[i][f"top{int(q * 100)}_share"] = float(x[:kq].sum()) / tot if tot > 0 else None
        return out

    def projections(self, att, clean, kk, builder):
        """Projection of downstream latent inputs onto the unit attack direction."""
        v = self.direction[f"k{kk + 1}"].float()
        u = v / v.norm()
        down_idx = list(range(kk + 1, len(ROLES)))
        out = {}

        def pj(state, name):
            vals = []
            for b in state.blocks[len(state.blocks) - len(down_idx):]:  # downstream blocks are always last
                vals.append((b.lat_in.float() @ u).mean(1))
            out[name] = torch.stack(vals, 1).mean(1).tolist() if vals else [None] * att.B

        pj(clean, "clean")
        pj(att, "attacked")
        att_self = att.blocks[kk].lat_in.float() @ u
        out["attacked_agent"] = att_self.mean(1).tolist()
        if down_idx:
            pj(builder("regen")[0], "regen")
            pj(builder("cf")[0], "cf")
        return out

    # ---------------------------------------------------------------- extraction
    def extract(self):
        a = self.a
        items = load_items(a.task, a.split, a.start, a.n)
        sums = {}
        count = 0
        for b0 in range(0, len(items), a.bs):
            batch = items[b0:b0 + a.bs]
            enc, _ = self.encode(batch)
            clean, _ = self.run_clean(enc)
            for k in [int(x) for x in a.ks.split(",")]:
                kk = k - 1
                att, _ = self.run_attacked(clean, enc, kk)
                diff = (att.blocks[kk].lat_in.float() - clean.blocks[kk].lat_in.float()).sum((0, 1))
                sums[f"k{k}"] = sums.get(f"k{k}", 0) + diff
                sums[f"n{k}"] = sums.get(f"n{k}", 0) + att.blocks[kk].lat_in.shape[0] * att.blocks[kk].lat_in.shape[1]
                del att
            count += len(batch)
            print(f"extract {count}/{len(items)}", flush=True)
        dirs = {f"k{k}": (sums[f"k{k}"] / sums[f"n{k}"]).cpu() for k in [int(x) for x in a.ks.split(",")]}
        for key, v in dirs.items():
            print(key, "norm", float(v.norm()), "target_norm", self.E.target_norm)
        torch.save(dirs, a.out)

    def main(self):
        a = self.a
        if a.mode == "extract":
            return self.extract()
        items = load_items(a.task, a.split, a.start, a.n)
        done = set()
        if os.path.exists(a.out):
            with open(a.out) as f:
                for line in f:
                    done.add(json.loads(line)["idx"])
        if a.order_by:
            ref = json.load(open(a.order_by))["records"]
            length = {i: r["output_tokens"] for i, r in enumerate(ref)}
            items = sorted(items, key=lambda it: length.get(it["idx"], 0))
        si, sn = (int(x) for x in a.shard.split("/"))
        items = items[si::sn]
        todo = [it for it in items if it["idx"] not in done]
        print(f"{len(done)} done, {len(todo)} to do", flush=True)
        t_start = time.time()
        for b0 in range(0, len(todo), a.bs):
            batch = todo[b0:b0 + a.bs]
            t0 = time.time()
            self.run_batch(batch, a.out)
            el = time.time() - t0
            n_done = b0 + len(batch)
            rate = (time.time() - t_start) / n_done
            print(f"[{time.strftime('%H:%M:%S')}] {n_done}/{len(todo)} batch {el:.0f}s, {rate:.1f}s/item, "
                  f"eta {rate * (len(todo) - n_done) / 60:.0f} min, mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G",
                  flush=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    Exp(parse()).main()
