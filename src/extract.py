"""Stage 2 — flatten to one row per document: turn-0 Odia/English prompt pair.

Mints example_id, applies the §4⑤ quality gates. Not yet implemented — built in
Stage 2. Run:  python -m src.extract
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
        "Stage 2 (extract) is not implemented yet. Scaffold only (Stage 0)."
    )


if __name__ == "__main__":
    raise SystemExit(main())
