# revoke/ — revocation experiments

Code for the experiments in the report. Everything runs on one GPU with PyTorch 2.8,
Hugging Face Transformers 4.57 and Datasets 5.0 (see `../requirements.txt`).

| file | what it does |
|---|---|
| `core.py` | LatentMAS pipeline with explicit slot bookkeeping (mask, RoPE position and span of every cache slot), the attention recorder used for dependence scores, CacheBlend-style selective recompute, the judger decoder and teacher-forced scoring |
| `prompts.py` | benign role prompts (verbatim from LatentMAS) and the misinformation-injection attack template (verbatim from Out of Sight) |
| `data.py` | GSM8K / OpenBookQA loaders and answer extraction |
| `run.py` | experiment driver (`--mode text`, `--mode latent`, `--mode extract`) |
| `analyze.py` | per-operator metrics with bootstrap CIs and McNemar tests → `analysis/<tag>/metrics.json` |
| `stats.py` | paired statistics used in the report (excess ΔNLL vs Regen, target-adoption and CFA McNemar tests, pooled tests) → `analysis/stats.json` |
| `make_figures.py` | report figures → `../report/figures/` |
| `gen_tables.py` | report tables → `../report/tables/` |
| `sanity.py` | checks against the reference LatentMAS implementation |
| `jobs/` | the exact job lists that produced `results/` (`queue.sh <gpu> <jobs file>`) |
| `results/` | per-item records of every run (gzipped JSONL) and the DiffMean directions |
| `logs/` | run logs |

## Operators (`--ops`)

`none`, `dropns` (Drop-all: mask the whole span, sink included), `drop` (mask the span, keep the
4 sink tokens), `neutral`, `purge`, `igpr10/25/50`, `rand10/25/50`, `recomp`, `regen`, `cf`
(Replay, the removal counterfactual) and `cf2` (Replay′: mask + rewind, mathematically equal to
`cf`; used as the noise ceiling).

## Reproducing the numbers

```bash
gunzip -k results/*.jsonl.gz ../repro/results/main/*.json.gz
python analyze.py results/gsm8k_text_m40.s0.jsonl results/gsm8k_text_m40.s1.jsonl --name gsm8k_text
python analyze.py results/obqa_text_m40.s0.jsonl results/obqa_text_m40.s1.jsonl --name obqa_text
python analyze.py results/gsm8k_transplant_m40.s0.jsonl results/gsm8k_transplant_m40.s1.jsonl --name gsm8k_transplant
python stats.py
python make_figures.py
python gen_tables.py
```

To regenerate the runs themselves, set `ENV_SCRIPT` to a script that exports `ENV` (a Python
environment) and run, for example, `bash jobs/queue.sh 0 jobs/gpu2_main.txt`. GSM8K jobs order
items by the output length of a reference LatentMAS run (`--order_by`); the per-item lengths are in
`../repro/results/main/`. The α = 8 and α = 2 lines in `jobs/gpu2_pilot.txt` were not run; the
DiffMean pilot reported in the paper is the α = 4 line.

A record (one line of a results file) holds, for one item: the gold answer, the attacker's target,
the clean run, and for every revoked agent `k1..k3` and every operator the judger's output text,
extracted answer, output length, recompute cost, and (for scored operators) the teacher-forced NLL
of the Replay trajectory and the KV residual; plus per-position attention dependence on the
revoked span and false-flag runs.
