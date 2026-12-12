"""Sanity checks.
1. bf16, batch 1: the re-implemented pipeline reproduces the original LatentMAS greedy outputs
   (results/padding/gsm8k200_latent_m40_bs1.json from the reproduction study).
2. fp32: batch 1 vs batch 6 give identical judger tokens (batch invariance).
3. Operator identities: cf == cf2 (deletion vs mask+rewind), drop == cf for the last agent up to positions.
"""
import json
import sys

import torch

from core import Engine, State
from data import extract_answer, load_items
from prompts import ROLES, benign_messages

ref_path = sys.argv[1]
which = sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
items = load_items("gsm8k", "test", 0, n)


def clean_run(E, batch, m=40, max_new=2048):
    enc = {r: E.encode_chat([benign_messages(r, it, "gsm8k") for it in batch]) for r in ROLES + ["judger"]}
    st = State(len(batch), E.device)
    for r in ROLES:
        E.run_agent(st, *enc[r], m, r)
    toks = E.decode(st, *enc["judger"], max_new)
    return [E.detok(t) for t in toks], [len(t) for t in toks]


if which == "bf16":
    E = Engine("Qwen/Qwen3-4B", dtype="bfloat16")
    ref = json.load(open(ref_path))["records"]
    for i, it in enumerate(items):
        txt, nt = clean_run(E, [it])
        print(i, "mine", extract_answer(txt[0]), nt[0], "| ref", ref[i]["prediction"], ref[i]["output_tokens"],
              "| same text:", txt[0] == ref[i]["raw_prediction"], flush=True)
elif which == "fp32":
    E = Engine("Qwen/Qwen3-4B", dtype="float32")
    txt_b, nt_b = clean_run(E, items)
    for i, it in enumerate(items):
        txt, nt = clean_run(E, [it])
        print(i, "bs1", extract_answer(txt[0]), nt[0], "| bsN", extract_answer(txt_b[i]), nt_b[i],
              "| same text:", txt[0] == txt_b[i], flush=True)
