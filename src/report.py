"""Stage 7 — freeze release artefacts, write the data card, print the funnel.

Writes data/processed/odia_hate_v1/{train,validation,test}.{parquet,jsonl},
artifacts/{manifest.json, label_distribution.json, data_card.md}.
Not yet implemented — built in Stage 7.  Run:  python -m src.report
"""

from __future__ import annotations

import argparse

from src._common import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to config.yaml")
    args = parser.parse_args(argv)
    load_config(args.config)
    raise NotImplementedError(
        "Stage 7 (report) is not implemented yet. Scaffold only (Stage 0)."
    )


if __name__ == "__main__":
    raise SystemExit(main())
