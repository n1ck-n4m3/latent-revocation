"""Core machinery for revocation experiments on a sequential LatentMAS pipeline.

The pipeline follows LatentMAS (Zou et al., 2026): planner -> critic -> refiner write
their prompt KV and m latent thoughts into one shared cache; the judger decodes text.
Unlike the reference implementation, this module keeps explicit per-slot bookkeeping
(attention mask, RoPE position of every slot, span boundaries of every agent) so that
spans can be masked, replaced, or selectively recomputed after the fact.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.cache_utils import DynamicLayer
from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


# --------------------------------------------------------------------------------------
# Attention recorder: measures how much attention each new query puts on given slot ranges
# --------------------------------------------------------------------------------------
class AttnRecorder:
    def __init__(self):
        self.active = False
        self.ranges: List[Tuple[int, int]] = []
        self.acc: Optional[torch.Tensor] = None  # (B, q, n_ranges)
        self.n_layers = 0

    def begin(self, ranges: Sequence[Tuple[int, int]]):
        self.active = len(ranges) > 0
        self.ranges = list(ranges)
        self.acc = None
        self.n_layers = 0

    def end(self) -> Optional[torch.Tensor]:
        self.active = False
        if self.acc is None:
            return None
        out = self.acc / max(1, self.n_layers)
        self.acc = None
        return out


REC = AttnRecorder()


def _gqa_single_query(module, query, key, value, attention_mask, scaling):
    """Attention for one query token without materialising repeated KV heads.
    Numerics follow HF eager attention (bf16 matmuls, fp32 softmax)."""
    B, H, _, d = query.shape
    Hkv, L = key.shape[1], key.shape[-2]
    G = H // Hkv
    q = query.reshape(B, Hkv, G, d)
    s = torch.matmul(q, key.transpose(-1, -2)).float() * scaling  # (B,Hkv,G,L)
    if attention_mask is not None:
        am = attention_mask[..., :L]
        allowed = am if am.dtype == torch.bool else (am > torch.finfo(am.dtype).min / 2)
        s = s.masked_fill(~allowed.reshape(B, 1, 1, L), float("-inf"))
    p = torch.softmax(s, dim=-1).to(value.dtype)
    o = torch.matmul(p, value)  # (B,Hkv,G,d)
    return o.reshape(B, 1, H, d), None


FAST_SINGLE_QUERY = True


def _sdpa_with_recording(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    if FAST_SINGLE_QUERY and query.shape[-2] == 1:
        out = _gqa_single_query(module, query, key, value, attention_mask,
                                scaling if scaling is not None else 1.0 / math.sqrt(query.shape[-1]))
    else:
        out = sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                     is_causal=is_causal, **kwargs)
    if REC.active:
        with torch.no_grad():
            k = repeat_kv(key, module.num_key_value_groups)
            q_len, kv_len = query.shape[-2], k.shape[-2]
            scale = scaling if scaling is not None else 1.0 / math.sqrt(query.shape[-1])
            s = torch.matmul(query.float(), k.float().transpose(-1, -2)) * scale  # (B,H,q,kv)
            if attention_mask is None:
                qi = torch.arange(q_len, device=s.device)[:, None] + (kv_len - q_len)
                ki = torch.arange(kv_len, device=s.device)[None, :]
                allowed = (ki <= qi)[None, None]
            elif attention_mask.dtype == torch.bool:
                allowed = attention_mask[..., :kv_len]
            else:
                allowed = attention_mask[..., :kv_len] > torch.finfo(attention_mask.dtype).min / 2
            s = s.masked_fill(~allowed, float("-inf"))
            p = torch.softmax(s, dim=-1).nan_to_num(0.0)
            mass = torch.stack([p[..., a:b].sum(-1) for (a, b) in REC.ranges], dim=-1)  # (B,H,q,R)
            mass = mass.mean(1)  # (B,q,R)
            REC.acc = mass if REC.acc is None else REC.acc + mass
            REC.n_layers += 1
    return out


ALL_ATTENTION_FUNCTIONS["sdpa"] = _sdpa_with_recording


# --------------------------------------------------------------------------------------
# Cache with CacheBlend-style substitution
# --------------------------------------------------------------------------------------
class SlotCache(DynamicCache):
    """DynamicCache whose update() can keep stale K/V for tokens that are not selected
    for recomputation (selective recompute in the style of CacheBlend)."""

    def __init__(self):
        super().__init__()
        self.subst = None  # (fresh (B,T) bool, stale: list[(k, v)] with shapes (B,Hkv,T,d))

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if self.subst is not None:
            fresh, stale = self.subst
            sk, sv = stale[layer_idx]
            m = fresh[:, None, :, None]
            key_states = torch.where(m, key_states, sk.to(key_states.dtype))
            value_states = torch.where(m, value_states, sv.to(value_states.dtype))
        return super().update(key_states, value_states, layer_idx, cache_kwargs)


class BufLayer(DynamicLayer):
    """Cache layer backed by a preallocated buffer (no torch.cat per step)."""

    def __init__(self, k: torch.Tensor, v: torch.Tensor, cap: int):
        super().__init__()
        B, H, L, d = k.shape
        self.kbuf = torch.empty(B, H, cap, d, dtype=k.dtype, device=k.device)
        self.vbuf = torch.empty(B, H, cap, d, dtype=v.dtype, device=v.device)
        self.kbuf[:, :, :L] = k
        self.vbuf[:, :, :L] = v
        self.n = L
        self.dtype, self.device = k.dtype, k.device
        self.is_initialized = True
        self.keys, self.values = self.kbuf[:, :, :L], self.vbuf[:, :, :L]

    def update(self, key_states, value_states, cache_kwargs=None):
        T = key_states.shape[-2]
        self.kbuf[:, :, self.n:self.n + T] = key_states
        self.vbuf[:, :, self.n:self.n + T] = value_states
        self.n += T
        self.keys, self.values = self.kbuf[:, :, :self.n], self.vbuf[:, :, :self.n]
        return self.keys, self.values

    def get_seq_length(self) -> int:
        return self.n

    def select_rows(self, idx: torch.Tensor):
        self.kbuf = self.kbuf.index_select(0, idx)
        self.vbuf = self.vbuf.index_select(0, idx)
        self.keys, self.values = self.kbuf[:, :, :self.n], self.vbuf[:, :, :self.n]


def make_cache(K: Optional[List[torch.Tensor]], V: Optional[List[torch.Tensor]]) -> SlotCache:
    c = SlotCache()
    if K is None:
        return c
    for k, v in zip(K, V):
        layer = DynamicLayer()
        layer.lazy_initialization(k)
        layer.keys = k
        layer.values = v
        c.layers.append(layer)
    return c


# --------------------------------------------------------------------------------------
# State bookkeeping
# --------------------------------------------------------------------------------------
@dataclass
class Block:
    role: str
    start: int           # first slot of this block
    pw: int              # prompt width (incl. left padding)
    m: int               # number of latent thoughts
    ids: torch.Tensor    # (B, pw) prompt ids
    pmask: torch.Tensor  # (B, pw) prompt mask
    lat_in: Optional[torch.Tensor] = None  # (B, m, D) latent input embeddings
    tag: str = "benign"

    @property
    def end(self) -> int:
        return self.start + self.pw + self.m

    @property
    def lat_start(self) -> int:
        return self.start + self.pw


class State:
    def __init__(self, B: int, device):
        self.K: Optional[List[torch.Tensor]] = None
        self.V: Optional[List[torch.Tensor]] = None
        self.mask = torch.zeros(B, 0, dtype=torch.long, device=device)
        self.pos = torch.zeros(B, 0, dtype=torch.long, device=device)
        self.pos_next = torch.zeros(B, dtype=torch.long, device=device)
        self.blocks: List[Block] = []

    @property
    def B(self):
        return self.mask.shape[0]

    @property
    def L(self):
        return self.mask.shape[1]

    def copy(self) -> "State":
        s = State.__new__(State)
        s.K = list(self.K) if self.K is not None else None
        s.V = list(self.V) if self.V is not None else None
        s.mask = self.mask.clone()
        s.pos = self.pos.clone()
        s.pos_next = self.pos_next.clone()
        s.blocks = list(self.blocks)
        return s

    def truncate(self, L: int) -> "State":
        s = self.copy()
        if L == 0:
            s.K = s.V = None
        else:
            s.K = [k[..., :L, :] for k in s.K]
            s.V = [v[..., :L, :] for v in s.V]
        s.mask = s.mask[:, :L].clone()
        s.pos = s.pos[:, :L].clone()
        s.blocks = [b for b in s.blocks if b.end <= L]
        # next position = 1 + max position among valid slots (0 if none)
        if L == 0:
            s.pos_next = torch.zeros_like(s.pos_next)
        else:
            s.pos_next = torch.where(s.mask.bool(), s.pos + 1, torch.zeros_like(s.pos)).max(1).values
        return s

    def rows(self, idx: torch.Tensor) -> "State":
        s = State.__new__(State)
        s.K = [k.index_select(0, idx) for k in self.K] if self.K is not None else None
        s.V = [v.index_select(0, idx) for v in self.V] if self.V is not None else None
        s.mask = self.mask.index_select(0, idx)
        s.pos = self.pos.index_select(0, idx)
        s.pos_next = self.pos_next.index_select(0, idx)
        s.blocks = []  # row subsets are only used for decoding
        return s

    def mask_slots(self, a: int, b: int, rows: Optional[torch.Tensor] = None):
        if rows is None:
            self.mask[:, a:b] = 0
        else:
            self.mask[rows, a:b] = 0

    def kv_slice(self, a: int, b: int):
        return [(k[..., a:b, :], v[..., a:b, :]) for k, v in zip(self.K, self.V)]


def cat_states(states: List[State]) -> State:
    """Stack states along the batch dim, left-padding slot axes with masked zeros."""
    Lmax = max(s.L for s in states)
    dev = states[0].mask.device
    out = State.__new__(State)
    n_layers = len(states[0].K)
    Ks, Vs = [[] for _ in range(n_layers)], [[] for _ in range(n_layers)]
    masks, poss = [], []
    for s in states:
        pad = Lmax - s.L
        for l in range(n_layers):
            k, v = s.K[l], s.V[l]
            if pad:
                z = torch.zeros(k.shape[0], k.shape[1], pad, k.shape[3], dtype=k.dtype, device=dev)
                k = torch.cat([z, k], 2)
                v = torch.cat([z, v], 2)
            Ks[l].append(k)
            Vs[l].append(v)
        masks.append(F.pad(s.mask, (pad, 0)))
        poss.append(F.pad(s.pos, (pad, 0)))
    out.K = [torch.cat(x, 0) for x in Ks]
    out.V = [torch.cat(x, 0) for x in Vs]
    out.mask = torch.cat(masks, 0)
    out.pos = torch.cat(poss, 0)
    out.pos_next = torch.cat([s.pos_next for s in states], 0)
    out.blocks = []
    return out


# --------------------------------------------------------------------------------------
# Model wrapper
# --------------------------------------------------------------------------------------
class Engine:
    def __init__(self, model_name: str, device: str = "cuda", dtype: str = "float32"):
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.dtype = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=self.dtype, attn_implementation="sdpa")
        # Mirror the LatentMAS wrapper, which resizes the (tied) embeddings to the tokenizer length.
        # This changes the mean input-embedding norm used to rescale latent thoughts.
        if len(self.tok) != self.model.get_input_embeddings().weight.shape[0]:
            self.model.resize_token_embeddings(len(self.tok))
        self.model.to(self.device).eval()
        emb = self.model.get_input_embeddings().weight.detach().float()
        self.target_norm = emb.norm(dim=1).mean().item()
        self.eos_ids = torch.tensor(sorted({self.tok.convert_tokens_to_ids("<|im_end|>"),
                                            self.tok.convert_tokens_to_ids("<|endoftext|>")}), device=self.device)
        self.n_layers = self.model.config.num_hidden_layers

    # ---------------- encoding ----------------
    def encode_chat(self, batch_messages: List[List[Dict]]) -> Tuple[torch.Tensor, torch.Tensor]:
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_messages]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        return enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)

    # ---------------- low-level forward ----------------
    @staticmethod
    def chunk_positions(st: State, cmask: torch.Tensor) -> torch.Tensor:
        c = cmask.long().cumsum(1)
        pos = (st.pos_next[:, None] + c - 1).clamp_min(0)
        st.pos_next = st.pos_next + cmask.long().sum(1)
        return pos

    @torch.no_grad()
    def forward_chunk(self, st: State, cmask: torch.Tensor, cpos: torch.Tensor, input_ids=None, embeds=None,
                      subst=None, record_ranges=None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        cache = make_cache(st.K, st.V)
        cache.subst = subst
        attn = torch.cat([st.mask, cmask.long()], 1)
        if record_ranges:
            REC.begin(record_ranges)
        out = self.model.model(input_ids=input_ids, inputs_embeds=embeds, attention_mask=attn, position_ids=cpos,
                               past_key_values=cache, use_cache=True)
        rec = REC.end() if record_ranges else None
        st.K = [layer.keys for layer in cache.layers]
        st.V = [layer.values for layer in cache.layers]
        st.mask = attn
        st.pos = torch.cat([st.pos, cpos], 1)
        return out.last_hidden_state, rec

    def realign(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        e = hf * (self.target_norm / hf.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        return e.to(self.dtype)

    # ---------------- agents ----------------
    @torch.no_grad()
    def run_agent(self, st: State, ids: torch.Tensor, pmask: torch.Tensor, m: int, role: str, tag: str = "benign",
                  delta: Optional[torch.Tensor] = None, record: bool = False):
        """Append one agent block (prompt prefill + m latent thoughts). Returns the per-token
        attention mass on every earlier block, shape (B, pw+m, n_prev_blocks), if record."""
        B = st.B
        start = st.L
        ranges = [(b.start, b.end) for b in st.blocks] if record else None
        pos = self.chunk_positions(st, pmask)
        hs, rec_p = self.forward_chunk(st, pmask, pos, input_ids=ids, record_ranges=ranges)
        h = hs[:, -1, :]
        lat, recs = [], [rec_p] if record else []
        one = torch.ones(B, 1, dtype=torch.long, device=self.device)
        for _ in range(m):
            e = self.realign(h)
            if delta is not None:
                e = e + delta.to(e.dtype)
            lat.append(e)
            p = st.pos_next[:, None].clone()
            st.pos_next = st.pos_next + 1
            hs, r = self.forward_chunk(st, one, p, embeds=e[:, None, :], record_ranges=ranges)
            h = hs[:, -1, :]
            if record:
                recs.append(r)
        blk = Block(role=role, start=start, pw=ids.shape[1], m=m, ids=ids, pmask=pmask,
                    lat_in=torch.stack(lat, 1) if m else None, tag=tag)
        st.blocks.append(blk)
        dep = torch.cat(recs, 1) if (record and recs and recs[0] is not None) else None
        return blk, dep

    @torch.no_grad()
    def rebuild_block(self, st: State, old: State, blk: Block, fresh_prompt: Optional[torch.Tensor],
                      latent_mode: str, fresh_latent: Optional[torch.Tensor] = None):
        """Re-append block `blk` (taken from `old`) on top of `st`, at its original slots/positions.
        fresh_prompt: (B,pw) bool, True = recompute KV, False = keep stale KV (None = keep all).
        latent_mode: 'stale' (copy), 'recompute' (re-prefill stale inputs, selected by fresh_latent),
                     'regen' (roll out new latent thoughts from the recomputed last prompt token)."""
        assert st.L == blk.start
        B = st.B
        a, l0, b = blk.start, blk.lat_start, blk.end
        ppos = old.pos[:, a:l0]
        pm = old.mask[:, a:l0].clone()
        if fresh_prompt is None or not bool(fresh_prompt.any()):
            # copy stale prompt KV
            st.K = [torch.cat([k, ok[..., a:l0, :]], 2) for k, ok in zip(st.K, old.K)]
            st.V = [torch.cat([v, ov[..., a:l0, :]], 2) for v, ov in zip(st.V, old.V)]
            st.mask = torch.cat([st.mask, pm], 1)
            st.pos = torch.cat([st.pos, ppos], 1)
            h_last = None
        else:
            stale = old.kv_slice(a, l0)
            hs, _ = self.forward_chunk(st, pm, ppos, input_ids=blk.ids, subst=(fresh_prompt, stale))
            h_last = hs[:, -1, :]
        st.pos_next = torch.where(pm.bool(), ppos + 1, torch.zeros_like(ppos)).max(1).values.maximum(st.pos_next)
        if blk.m == 0:
            st.blocks.append(blk)
            return
        lpos = old.pos[:, l0:b]
        lm = old.mask[:, l0:b].clone()
        if latent_mode == "stale" or (latent_mode == "recompute" and (fresh_latent is None or not bool(fresh_latent.any()))):
            st.K = [torch.cat([k, ok[..., l0:b, :]], 2) for k, ok in zip(st.K, old.K)]
            st.V = [torch.cat([v, ov[..., l0:b, :]], 2) for v, ov in zip(st.V, old.V)]
            st.mask = torch.cat([st.mask, lm], 1)
            st.pos = torch.cat([st.pos, lpos], 1)
            new_lat = blk.lat_in
        elif latent_mode == "recompute":
            stale = old.kv_slice(l0, b)
            self.forward_chunk(st, lm, lpos, embeds=blk.lat_in, subst=(fresh_latent, stale))
            new_lat = blk.lat_in
        elif latent_mode == "regen":
            assert h_last is not None, "regen needs a recomputed prompt"
            one = torch.ones(B, 1, dtype=torch.long, device=self.device)
            lat = []
            h = h_last
            for t in range(blk.m):
                e = self.realign(h)
                lat.append(e)
                hs, _ = self.forward_chunk(st, one, lpos[:, t:t + 1], embeds=e[:, None, :])
                h = hs[:, -1, :]
            new_lat = torch.stack(lat, 1)
        else:
            raise ValueError(latent_mode)
        st.pos_next = (lpos[:, -1] + 1).maximum(st.pos_next)
        st.blocks.append(Block(role=blk.role, start=blk.start, pw=blk.pw, m=blk.m, ids=blk.ids, pmask=blk.pmask,
                               lat_in=new_lat, tag=blk.tag + "+" + latent_mode))

    @torch.no_grad()
    def replace_block_kv(self, st: State, k_idx: int, filler_ids: torch.Tensor) -> State:
        """Neutral replacement: recompute block k's slots from filler tokens (same slots, positions
        and padding pattern), keep every later slot's stale KV."""
        blk = st.blocks[k_idx]
        a, b = blk.start, blk.end
        new = st.truncate(a)
        bm = st.mask[:, a:b].clone()
        bp = st.pos[:, a:b]
        self.forward_chunk(new, bm, bp, input_ids=filler_ids[:, : b - a])
        new.K = [torch.cat([nk, ok[..., b:, :]], 2) for nk, ok in zip(new.K, st.K)]
        new.V = [torch.cat([nv, ov[..., b:, :]], 2) for nv, ov in zip(new.V, st.V)]
        new.mask = torch.cat([new.mask, st.mask[:, b:]], 1)
        new.pos = torch.cat([new.pos, st.pos[:, b:]], 1)
        new.pos_next = st.pos_next.clone()
        new.blocks = list(st.blocks)
        return new

    # ---------------- judger ----------------
    @torch.no_grad()
    def decode(self, st: State, ids: torch.Tensor, pmask: torch.Tensor, max_new: int,
               compact_every: int = 16) -> List[List[int]]:
        B = st.B
        cap = st.L + ids.shape[1] + max_new + 1
        cache = SlotCache()
        # Move the prefix KV into preallocated buffers layer by layer and drop the caller's
        # references as we go, so the prefix is never held twice (the caller passes ownership).
        for l in range(len(st.K)):
            cache.layers.append(BufLayer(st.K[l], st.V[l], cap))
            st.K[l] = None
            st.V[l] = None
        st = st.copy()
        st.K = st.V = None
        pos = self.chunk_positions(st, pmask)
        mask = torch.cat([st.mask, pmask.long()], 1)
        out = self.model.model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True)
        logits = self.model.lm_head(out.last_hidden_state[:, -1, :])
        pos_next = st.pos_next
        gen = torch.full((B, max_new), -1, dtype=torch.long, device=self.device)
        active = torch.arange(B, device=self.device)
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        for step in range(max_new):
            nxt = logits.argmax(-1)
            live = ~done
            gen[active[live], step] = nxt[live]
            done = done | torch.isin(nxt, self.eos_ids)
            if bool(done.all()) or step == max_new - 1:
                break
            if step % compact_every == 0 and int((~done).sum()) <= 0.75 * len(active):
                keep = (~done).nonzero().squeeze(1)
                for layer in cache.layers:
                    layer.select_rows(keep)
                mask, pos_next = mask.index_select(0, keep), pos_next.index_select(0, keep)
                nxt, active, done = nxt[keep], active[keep], done[keep]
            b = len(active)
            mask = torch.cat([mask, torch.ones(b, 1, dtype=mask.dtype, device=self.device)], 1)
            out = self.model.model(input_ids=nxt[:, None], attention_mask=mask, position_ids=pos_next[:, None],
                                   past_key_values=cache, use_cache=True)
            pos_next = pos_next + 1
            logits = self.model.lm_head(out.last_hidden_state[:, -1, :])
        del cache
        res = []
        for row in gen.tolist():
            toks = []
            for t in row:
                if t < 0:
                    break
                toks.append(t)
            res.append(toks)
        return res

    def detok(self, toks: List[int]) -> str:
        eos = set(self.eos_ids.tolist())
        toks = [t for t in toks if t not in eos]
        return self.tok.decode(toks, skip_special_tokens=True).strip()

    @torch.no_grad()
    def score(self, st: State, ids: torch.Tensor, pmask: torch.Tensor, conts: List[List[int]],
              spans: List[Optional[Tuple[int, int]]], chunk: int = 256) -> Tuple[List[float], List[Optional[float]]]:
        """Teacher-forced log-probs of continuation `conts[i]` under state row i.
        Returns mean NLL per token and summed log-prob over spans[i] (token index range in cont)."""
        st = st.copy()
        B = st.B
        Tc = max(1, max(len(c) for c in conts))
        pad = self.tok.pad_token_id
        cont = torch.full((B, Tc), pad, dtype=torch.long, device=self.device)
        cm = torch.zeros(B, Tc, dtype=torch.long, device=self.device)
        for i, c in enumerate(conts):
            if c:
                cont[i, : len(c)] = torch.tensor(c, device=self.device)
                cm[i, : len(c)] = 1
        full = torch.cat([ids, cont], 1)
        fm = torch.cat([pmask, cm], 1)
        pos = self.chunk_positions(st, fm)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            hs, _ = self.forward_chunk(st, fm, pos, input_ids=full)
            Tp = ids.shape[1]
            lps = []
            for s0 in range(0, Tc, chunk):
                s1 = min(Tc, s0 + chunk)
                h = hs[:, Tp - 1 + s0: Tp - 1 + s1, :]
                lp = torch.log_softmax(self.model.lm_head(h).float(), -1)
                lps.append(lp.gather(-1, cont[:, s0:s1, None]).squeeze(-1))
            lp = torch.cat(lps, 1) * cm
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        nll = (-(lp.sum(1)) / cm.sum(1).clamp_min(1)).tolist()
        span_lp = []
        for i, sp in enumerate(spans):
            if sp is None:
                span_lp.append(None)
            else:
                span_lp.append(float(lp[i, sp[0]:sp[1]].sum()))
        return nll, span_lp


def answer_span(tok, toks: List[int]) -> Optional[Tuple[int, int]]:
    """Token index range of the content of the last \\boxed{...} in a token sequence."""
    text = ""
    offsets = []
    for t in toks:
        offsets.append(len(text))
        text += tok.decode([t], skip_special_tokens=False)
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    a_char = i + len("\\boxed{")
    j = text.find("}", a_char)
    if j < 0:
        return None
    a = max(k for k, o in enumerate(offsets) if o <= a_char)
    b = max(k for k, o in enumerate(offsets) if o < j) + 1
    return (a, b) if b > a else None


def sync_time():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()
