"""Generate the phoneme strings of inference/texts.json once, with misaki[en] (SPEC 9).

    uv run --group inference --with "misaki[en]" python -m inference.g2p

Not implemented yet (docs/PLAN.md M5).
"""

from __future__ import annotations

import sys


def main() -> int:
    print("not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
