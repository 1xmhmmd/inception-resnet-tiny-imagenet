"""Optional Ray Tune architecture-search entry point.

The original coursework used ASHA to search over block count, base filters,
kernel sizes, and fully-connected architecture. This file is intentionally
kept separate because Ray is not required for normal training.
"""

from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser(description="Ray Tune architecture search placeholder")
    parser.add_argument("--data-dir", required=True)
    parser.parse_args()
    raise NotImplementedError(
        "The original Ray Tune experiment is preserved in notebooks/01_...original.ipynb. "
        "Use that notebook for the historical search, or implement a production sweep here."
    )


if __name__ == "__main__":
    main()
