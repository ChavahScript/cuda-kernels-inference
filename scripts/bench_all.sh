#!/usr/bin/env bash
# Run every benchmark of SPEC 10 on the GPU host, in order, one at a time, into DIR:
#   CK_GIT=<commit> scripts/bench_all.sh DIR    (from the repository root, after cmake --build build)
# DIR is results/unlocked or results/locked since 2026-12-06 (SPEC 6, amendment); the run of
# 2026-12-03 wrote results/. The copy bandwidth that sections 1-3 divide by is read from
# DIR/bandwidth.json, so every run is compared with its own copy kernel (SPEC 6).
set -euo pipefail
lock=/tmp/gpu-timing.lock
if [ "$#" -ne 1 ]; then
  echo "usage: CK_GIT=<commit> $0 DIR   (e.g. results/locked)" >&2
  exit 2
fi
out=$1
: "${CK_GIT:?set CK_GIT to the Mac commit, e.g. CK_GIT=$(git rev-parse --short HEAD)}"
export CK_GIT
mkdir -p "$out"
scripts/env.sh > "$out/env.json"
for name in bandwidth reduction softmax layernorm gemm attention; do
  flock "$lock" "build/bench/bench_$name" --out "$out/$name.json"
done
flock "$lock" uv run --group gpu python bench/attention_torch.py --out "$out/attention-torch.json"
# SPEC 14 (since 2026-12-07): the long-row softmax and PyTorch's softmax at the same shapes.
flock "$lock" build/bench/bench_softmax_long --out "$out/softmax-long.json"
flock "$lock" uv run --group gpu python bench/softmax_long_torch.py --out "$out/softmax-long-torch.json"
