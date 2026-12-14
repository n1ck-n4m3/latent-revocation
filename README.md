# Dropping Is Not Forgetting: Influence Laundering in Latent Multi-Agent Systems

Code, data, and report for a CSE 587 (Penn State, Fall 2026) final project by Qize (Nathan) Zhang.

In [LatentMAS](https://github.com/Gen-Verse/LatentMAS) ([Zou et al., 2026](https://arxiv.org/abs/2511.20639)),
a planner, a critic, a refiner, and a judger share one KV cache and exchange continuous latent
thoughts instead of text. If an agent later turns out to be compromised, the obvious repair is to
drop its span from the cache. But every downstream agent computed its own state while attending
to that span. This project measures how much of the attacker's influence survives the drop
(*influence laundering*) and compares ten repair operators against the exact removal
counterfactual (replay of the downstream agents without the revoked agent).

**Report:** [`report/main.pdf`](report/main.pdf) (ACL format; LaTeX source in `report/`).

## Main findings (Qwen3-4B, GSM8K and OpenBookQA, 300 items each)

- **Naive dropping breaks the system.** The planner's span holds the attention sink. Masking all
  of it drops GSM8K accuracy to 2.7%. Keeping its first four tokens restores 86.7%.
- **Answer-level laundering is small but real.** Pooled over both datasets, Drop disagrees with the
  counterfactual on 10.7% of planner revocations, against 7.0% when the downstream agents are
  recomputed under the same mask (exact McNemar p = 0.002). On OpenBookQA the attacker's option
  survives Drop on 14/300 items, against 5/300 under exact replay (p = 0.02).
- **Distribution-level residue is clear.** After the planner is revoked, the cache left by Drop is
  0.06–0.08 nats/token farther from the counterfactual than a recomputed one. After the critic is
  revoked, the gap is indistinguishable from zero.
- **Repairs.** Recomputing a quarter of the downstream positions, ranked by attention on the revoked
  span (IGPR), removes 38–64% of the residue. One parallel recompute of all positions removes
  53–86%. Only regenerating the latent thoughts removes all of it. At the same budget, the attention
  ranking matters: on a fully scored 192-item comparison, IGPR-.25 removes 64% of the residue and
  random positions remove 14%.
- **Most of the attack does not travel through latent thoughts.** Transplanting only the attacked
  planner's latent thoughts into a benign run changes 10.7% of answers (about the noise floor),
  against 56.7% for the full text attack.

Greedy bfloat16 decoding is not bit-stable (7–9% of answers differ between mathematically
identical runs), so every comparison is made against a second, mathematically identical replay
(Replay′) and tested with paired statistics.

## Repository layout

| path | contents |
|---|---|
| `revoke/` | experiment code (pipeline with slot bookkeeping, repair operators, driver, analysis, figures); see [`revoke/README.md`](revoke/README.md) |
| `revoke/results/` | per-item records of every run as gzipped JSONL: judger outputs, extracted answers, costs, teacher-forced NLL, KV residuals, attention dependence, for every operator and revoked agent |
| `revoke/analysis/` | computed metrics (`metrics.json` per setting, `stats.json`, `selection.json`) |
| `revoke/jobs/`, `revoke/logs/` | exact job lists and run logs |
| `repro/results/main/` | per-item output lengths of a reference LatentMAS run, used to order GSM8K items |
| `report/` | LaTeX source, figures, tables, and the compiled PDF |

## Reproducing

```bash
pip install -r requirements.txt
cd revoke
gunzip -k results/*.jsonl.gz ../repro/results/main/*.json.gz
python analyze.py results/gsm8k_text_m40.s0.jsonl results/gsm8k_text_m40.s1.jsonl --name gsm8k_text
python analyze.py results/obqa_text_m40.s0.jsonl results/obqa_text_m40.s1.jsonl --name obqa_text
python analyze.py results/gsm8k_transplant_m40.s0.jsonl results/gsm8k_transplant_m40.s1.jsonl --name gsm8k_transplant
python stats.py && python make_figures.py && python gen_tables.py
```

Re-running the experiments themselves needs a GPU with about 40 GB of memory. The main grid took
about 11 GPU-hours on two RTX A6000s. See `revoke/README.md` for details.

## Data and code sources

- Benchmarks: [GSM8K](https://huggingface.co/datasets/openai/gsm8k) ([Cobbe et al., 2021](https://arxiv.org/abs/2110.14168)) and
  [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) ([Mihaylov et al., 2018](https://aclanthology.org/D18-1260/)), loaded from the Hugging Face Hub.
- Model: [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) ([Yang et al., 2025](https://arxiv.org/abs/2505.09388)).
- Benign agent prompts are copied verbatim from [LatentMAS](https://github.com/Gen-Verse/LatentMAS) (Apache-2.0).
  The misinformation-injection attack template is copied verbatim from
  [Out of Sight, Not Out of Mind](https://github.com/mnmn-f/Out-of-Sight-LatentAttack) (Apache-2.0;
  [Wang et al., EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2093/)). See [`NOTICE`](NOTICE).

## License

Apache-2.0 (see [`LICENSE`](LICENSE)).
