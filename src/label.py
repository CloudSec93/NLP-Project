"""Stage 3 — teacher inference: p(hate) for every English prompt.

fp16 on the T4, max_length 512, length-sorted batching, checkpoint + resume.
Asserts teacher id2label at load. Not yet implemented — built in Stage 3.
Run:  python -m src.label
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
        "Stage 3 (label) is not implemented yet. Scaffold only (Stage 0)."
    )


if __name__ == "__main__":
    raise SystemExit(main())
