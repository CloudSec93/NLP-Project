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
| 1 — acquire (column-pruned parquet) | `src/acquire.py` | not started |
| 2 — extract turn-0 prompt pairs | `src/extract.py` | not started |
| 3 — teacher inference (`p(hate)`) | `src/label.py` | not started |
| 4 — threshold + filter (0.90 / 0.05) | `src/filter.py` | not started |
| 5 — exact + near-duplicate dedup | `src/dedup.py` | not started |
| 6 — balance + deterministic split | `src/balance_split.py` | not started |
| 7 — freeze + data card | `src/report.py` | not started |

## Pinned artefacts

| Role | Identifier | Revision |
|---|---|---|
| Dataset | `ai4bharat/indic-align` (`Toxic_Matrix`, `HHRLHF_T`, `Dolly_T`) | `032b6a9070e7f85f1a38e0506419f4590a20455a` |
| Dataset — parquet convert | `refs/convert/parquet` | `40d2d14e81a45934c111a80ffe61429606513355` |
| Teacher (labeller) | `facebook/roberta-hate-speech-dynabench-r4-target` | `391c99ab8b3f65beb77746a2cf6ddf1ddf9817e6` |

`id2label = {0: "nothate", 1: "hate"}`, asserted at load. Thresholds 0.90 / 0.05 are fixed
by the assignment; changing them in `config.yaml` fails loudly.

## Data volume (Stage 1 will download to `data/raw/`)

Read from the Hugging Face hosted parquet (`refs/convert/parquet`), then column-pruned on
read to `doc_id, num_turns, eng_Latn, ory_Orya`:

| Config | Rows | Full parquet (all 28 languages) |
|---|---:|---:|
| `Toxic_Matrix` | 90,352 | ~1.27 GB |
| `HHRLHF_T` | 32,669 | ~0.29 GB |
| `Dolly_T` | 15,011 | ~0.15 GB |
| **Total** | **138,032** | **~1.71 GB on disk** |

Colab free tier has ~107 GB disk and ~12.7 GB RAM — disk is fine, RAM is the constraint,
which is why the read is column-pruned. A cached run does not re-download.

## Reproduction

Fresh Google Colab T4 (or any Linux box with Python 3.10+):

```bash
git clone <this-repo> && cd odiaeval-hate-task1
bash reproduce.sh
```

`reproduce.sh` currently runs Stage 0 only: installs pinned deps and writes
`artifacts/manifest.json` after verifying every pinned revision resolves on the Hub. Later
stages are wired in as they are built.

### Run Stage 0 directly

```bash
pip install -r requirements.txt
python -m src.resolve_manifest          # writes artifacts/manifest.json
```

### Tests

```bash
pip install pytest
pytest
```

Stage 0 tests cover script-purity scoring (Odia / Latin / mixed / boundary), dedup
normalisation, deterministic split assignment (including stability under row insertion),
and the fixed-threshold guard.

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
