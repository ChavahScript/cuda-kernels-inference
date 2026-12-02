"""Summarise results/ncu/*.csv into results/ncu/summary.json (SPEC 8).

    uv run --no-project --python 3.13 scripts/ncu_summary.py

Not implemented yet (docs/PLAN.md M4).
"""

from __future__ import annotations

import sys


def main() -> int:
    print("not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
