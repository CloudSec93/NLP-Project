"""Stage 5 — exact + near-duplicate deduplication on the Odia text (§4④).

Exact dedup on the normalised form, then MinHash+LSH clustering (char 5-grams,
Jaccard 0.85). One representative per cluster; dedup_group kept on every row.
Not yet implemented — built in Stage 5.  Run:  python -m src.dedup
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
        "Stage 5 (dedup) is not implemented yet. Scaffold only (Stage 0)."
    )


if __name__ == "__main__":
    raise SystemExit(main())
