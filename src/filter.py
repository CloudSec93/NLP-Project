"""Stage 4 — apply the 0.90 / 0.05 teacher thresholds; discard the middle band.

Then compute the label × source_config contingency table and normalised mutual
information (§4①). Not yet implemented — built in Stage 4.
Run:  python -m src.filter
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
        "Stage 4 (filter) is not implemented yet. Scaffold only (Stage 0)."
    )


if __name__ == "__main__":
    raise SystemExit(main())
