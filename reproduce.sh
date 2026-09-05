#!/usr/bin/env bash
# =============================================================================
# OdiaEval hate-speech dataset — one-command reproduction (spec §8)
# Target: fresh Google Colab T4, Python 3.10+. Run from the repo root:
#     bash reproduce.sh
#
# Produces the frozen artefacts under data/processed/odia_hate_v1/ and
# artifacts/. Running it twice yields byte-identical output parquet.
#
# Stages are wired in as they are built. Anything past the last implemented
# stage is a no-op placeholder for now (Stage 0 scaffold).
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")"

echo "==> [0/7] environment + pinned-SHA manifest"
python -m pip install -q -r requirements.txt
python -m src.resolve_manifest

echo "==> [1/7] acquire IndicAlign (column-pruned, cached to data/raw/)"
python -m src.acquire

echo "==> [2/7] extract turn-0 Odia/English prompt pairs"
python -m src.extract

echo "==> [3/7] teacher inference (canary, then p(hate) for every English prompt)"
python -m src.label --hatecheck

echo "==> [4/7] threshold + filter (0.90 / 0.05) + confounding analysis"
python -m src.filter

echo "==> [5/7] exact + near-duplicate dedup"
python -m src.dedup --sweep 20000

# --- stages below are built one at a time; uncomment as they land -------------
# echo "==> [6/7] balance + deterministic stratified split"
# python -m src.balance_split
#
# echo "==> [7/7] freeze release artefacts + data card"
# python -m src.report

echo
echo "Stages 0-5 complete. See artifacts/stage_stats.json and label_distribution.json."
