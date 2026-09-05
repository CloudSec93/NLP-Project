# OdiaEval — hate-speech dataset & weak-labelling pipeline (Task 1)

Builds a **frozen, reproducible, machine-translated Odia hate-speech dataset** from
`ai4bharat/indic-align`, weak-labelled through a pinned RoBERTa teacher. The dataset is
consumed by the modelling half of the project (fine-tuning `ai4bharat/IndicBERTv2-MLM-only`)
— **this repository does not train or evaluate any model.**

See [`CLAUDE.md`](CLAUDE.md) for the standing constraints and the scope boundary, and
[`PROMPT.md`](PROMPT.md) for the full build spec. The handoff schema the modelling half
depends on is **`PROMPT.md` §7**.

> ⚠️ **`text_eng` must never be given to the student model.** It is shipped in the release
> for labelling evidence and error analysis only. It is a trivially available leak.

## Status

| Stage | Module | State |
|---|---|---|
| 0 — scaffold + pinned-SHA manifest | `src/resolve_manifest.py` | **done** |
| 1 — acquire (column-pruned parquet) | `src/acquire.py` | **done** |
| 2 — extract turn-0 prompt pairs | `src/extract.py` | **done** |
| 3 — teacher inference (`p(hate)`) | `src/label.py` | **done** |
| 4 — threshold + filter (0.90 / 0.05) | `src/filter.py` | **done** |
| 5 — exact + near-duplicate dedup | `src/dedup.py` | **done** |
| 6 — balance + deterministic split | `src/balance_split.py` | **done** |
| 7 — freeze + data card | `src/report.py` | not started |

## Pinned artefacts

| Role | Identifier | Revision |
|---|---|---|
| Dataset | `ai4bharat/indic-align` (`Toxic_Matrix`, `HHRLHF_T`, `Dolly_T`) | `032b6a9070e7f85f1a38e0506419f4590a20455a` |
| Dataset — parquet convert | `refs/convert/parquet` | `40d2d14e81a45934c111a80ffe61429606513355` |
| Teacher (labeller) | `facebook/roberta-hate-speech-dynabench-r4-target` | `391c99ab8b3f65beb77746a2cf6ddf1ddf9817e6` |

`id2label = {0: "nothate", 1: "hate"}`, asserted at load. Thresholds 0.90 / 0.05 are fixed
by the assignment; changing them in `config.yaml` fails loudly.

## Data volume

Stage 1 reads the Hugging Face hosted parquet at the pinned `refs/convert/parquet`
revision and keeps only `doc_id, num_turns, eng_Latn, ory_Orya`. Default mode is
**`stream`**: the remote parquet is range-read row group by row group and columns are
pruned before anything is materialised, so the 1.71 GB source is **never stored locally**.

| Config | Rows | Source parquet (28 langs) | Cached after pruning |
|---|---:|---:|---:|
| `Toxic_Matrix` | 90,352 | ~1.27 GB | 51.6 MB |
| `HHRLHF_T` | 32,669 | ~0.29 GB | 11.9 MB |
| `Dolly_T` | 15,011 | ~0.15 GB | 7.2 MB |
| **Total** | **138,032** | **~1.71 GB** | **70.7 MB (4.1%)** |

`data/raw/<config>.parquet` *is* the cache — a rerun does zero network I/O. Row groups are
staged to `data/raw/_partial/<config>/` as they arrive, so a dropped Colab session resumes
where it stopped instead of refetching. `--mode download` fetches the full source to
`data/raw/hf/` first (fallback for flaky networks); peak RAM in either mode is one pruned
row group, a few MB.

## Reproduction

Fresh Google Colab T4 (or any Linux box with Python 3.10+):

```bash
git clone <this-repo> && cd odiaeval-hate-task1
bash reproduce.sh
```

`reproduce.sh` currently runs Stages 0–6: installs pinned deps, verifies every pinned
revision resolves on the Hub and writes `artifacts/manifest.json`, then acquires the three
configs into `data/raw/`, then extracts the turn-0 prompt pairs. Later stages are wired in
as they are built. Stage 1 takes about 13 minutes cold and seconds warm; Stage 2 about a
minute.

### Run stages directly

```bash
pip install -r requirements.txt
python -m src.resolve_manifest          # Stage 0 -> artifacts/manifest.json
python -m src.acquire                   # Stage 1 -> data/raw/<config>.parquet
python -m src.extract                   # Stage 2 -> data/interim/pairs.parquet
python -m src.canary --hatecheck        # prove the teacher (no corpus needed)
python -m src.label  --hatecheck        # Stage 3 -> data/interim/scored.parquet
python -m src.filter                    # Stage 4 -> data/interim/labelled.parquet
python -m src.dedup  --sweep 20000       # Stage 5 -> data/interim/deduped.parquet
python -m src.balance_split             # Stage 6 -> data/interim/split.parquet
python -m src.agreement sample          # optional: human-agreement CSVs to fill
```

Stage 3 refuses to score the corpus until the teacher passes an orientation canary
(`tests/fixtures/canary.py`). It scores in length-sorted batches, checkpoints to
`data/interim/_scores/shard_*.parquet` every 200 batches, and verifies on completion that
the shards cover the Stage 2 row set exactly — no gaps, no duplicates.

Stage 2 refuses to write output if any single quality gate drops more than
`extract.max_gate_drop_pct` (2%) of a config — that would mean the gate or its premise is
wrong. Pass `--allow-high-drop` to proceed deliberately after looking at the sampled
rejects.

### Tests

```bash
pip install pytest
pytest
```

138 tests. Stage 0 covers script-purity scoring (Odia / Latin / mixed / boundary), dedup
normalisation, deterministic split assignment (including stability under row insertion),
and the fixed-threshold guard. Stage 1 covers the source-schema assertions and turn-0
extraction on a fixture with a single-turn row, a multi-turn row, and a row whose
English/Odia turn counts disagree — including an assertion that index `[1]` (the assistant
response) can never surface. Stage 2 covers the gates, their fixed ordering (first failure
is the recorded reason, so every row is counted exactly once), NFC-before-gating, and the
inclusive length and purity boundaries. Stage 3 covers the `id2label` orientation
assertions (including that an inverted map is fatal and a case change is *not* normalised
away), the canary tiers, threshold banding at exactly 0.05/0.90 and just either side, the
6-dp rounding, and checkpoint resume — kill mid-run, restart, assert the union covers the
input exactly once. Stage 4 covers banding at the exact inclusive bounds, the mutual
information and Cramer's V implementations against known-answer tables, the yield
escalation rule, deterministic order-independent stratified sampling, Cohen's kappa, and
a check that the blind-annotation CSV can never carry the teacher's label. Stage 5 covers
union-find determinism, shingling, clustering that is independent of input order, and the
majority-cell tie-break — including that a 4-HATE/1-NON_HATE cluster never survives as its
NON_HATE member. Stage 6 covers quota allocation, order-independent downsampling that
never upsamples, and the leakage check — that a shared `dedup_group` always lands in one
split, plus a companion test showing that hashing `example_id` instead *would* leak.

## Layout

```
config.yaml            every tunable; thresholds fixed at 0.90 / 0.05
requirements.txt       == pins
reproduce.sh           one-command reproduction
src/                   one module per stage + _common / textnorm / hashing
tests/                 real assertions on fixture data
docs/                  the professor's assignment .docx / .pptx (source of truth)
data/{raw,interim,processed}/   git-ignored; rebuilt by the pipeline
artifacts/             manifest.json, stage_stats.json, data_card.md, label_distribution.json
```

## Determinism

Seed 42 everywhere. Split membership is `sha256(f"{seed}:{dedup_group}")` bucketed by
proportion — a pure function of a stable id, independent of row order. `p(hate)` is
rounded to 6 decimals before thresholding so GPU floating-point non-determinism cannot
flip boundary rows between runs. Same commit + same `config.yaml` → byte-identical release
parquet.
