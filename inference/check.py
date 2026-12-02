"""Output check: GPU audio against CPU audio within the SPEC 9 tolerance.

    uv run --group inference python -m inference.check --out results/inference-check.json

Not implemented yet (docs/PLAN.md M5).
"""

from __future__ import annotations

import sys


def main() -> int:
    print("not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
