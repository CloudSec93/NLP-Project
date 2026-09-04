"""Stage 6 — balance HATE/NON_HATE (downsample majority) + deterministic split.

Cluster-aware, stratified by (label, source_config), 80/10/10, seed 42.
Uses src.hashing.assign_split. Not yet implemented — built in Stage 6.
Run:  python -m src.balance_split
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
        "Stage 6 (balance_split) is not implemented yet. Scaffold only (Stage 0)."
    )


if __name__ == "__main__":
    raise SystemExit(main())
