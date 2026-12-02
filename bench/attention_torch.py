"""Time torch.nn.functional.scaled_dot_product_attention at the SPEC 5 benchmark shapes.

    flock /tmp/gpu-timing.lock uv run --group gpu python bench/attention_torch.py \
        --out results/attention-torch.json

Not implemented yet (docs/PLAN.md M3).
"""

from __future__ import annotations

import sys


def main() -> int:
    print("not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
