"""Time Kokoro-82M on one ONNX Runtime provider and write a results file (SPEC 9).

    flock /tmp/gpu-timing.lock uv run --group inference python -m inference.run \
        --provider {cpu,cuda,trt} --out results/inference-<provider>.json

Not implemented yet (docs/PLAN.md M5).
"""

from __future__ import annotations

import sys


def main() -> int:
    print("not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
