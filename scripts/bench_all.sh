#!/usr/bin/env bash
# Run every benchmark of SPEC 10 on the GPU host, in order, one at a time.
#   scripts/bench_all.sh            (from the repository root, after cmake --build build)
set -euo pipefail
lock=/tmp/gpu-timing.lock
mkdir -p results
scripts/env.sh > results/env.json
: "${CK_GIT:?set CK_GIT to the Mac commit, e.g. CK_GIT=$(git rev-parse --short HEAD)}"
export CK_GIT
for name in bandwidth reduction softmax layernorm gemm attention; do
  flock "$lock" "build/bench/bench_$name" --out "results/$name.json"
done
flock "$lock" uv run --group gpu python bench/attention_torch.py --out results/attention-torch.json
