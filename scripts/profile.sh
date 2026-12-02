#!/usr/bin/env bash
# SPEC 8: Nsight Compute per kernel version, CSV under results/ncu/.
#   flock /tmp/gpu-timing.lock scripts/profile.sh
# Not implemented yet (docs/PLAN.md M4): needs a --profile mode in the benchmark mains that
# runs one shape once, so ncu captures exactly one launch per version.
set -euo pipefail
echo "profile.sh: not implemented yet" >&2
exit 2
