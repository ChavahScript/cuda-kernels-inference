#!/usr/bin/env bash
# SPEC 8: Nsight Compute for every kernel version at its profiling shape. One CSV per version
# in results/ncu/, then results/ncu/summary.json from scripts/ncu_summary.py.
#   flock /tmp/gpu-timing.lock scripts/profile.sh     (from the repository root, after the build)
# bench/profile_kernel.cu runs the kernel once as warm-up and once inside an NVTX range
# "ck_profile"; ncu captures only that range. The binary reports (.ncu-rep) stay in a temporary
# directory and are not committed. NCU="sudo -n ncu" if counters need root (never a driver change).
set -euo pipefail
ncu_cmd=${NCU:-ncu}
exe=build/bench/profile_kernel
tmp=${CK_PROFILE_TMP:-/tmp/ck-profile}
mkdir -p results/ncu "$tmp"
rm -f results/ncu/FAILED.txt

sections=(--section SpeedOfLight --section MemoryWorkloadAnalysis
          --section ComputeWorkloadAnalysis --section Occupancy --section LaunchStats)
# Tensor-pipe utilisation (SPEC 8, T4.5), asked for GEMM v4 and cuBLAS only.
tensor_metric=sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active

profile() {  # profile <csv name> <profile_kernel name> [extra ncu args...]
  local csv=$1 name=$2
  shift 2
  if ! $ncu_cmd --nvtx --nvtx-include ck_profile "${sections[@]}" "$@" --force-overwrite \
        -o "$tmp/$csv" "$exe" "$name" > "$tmp/$csv.log" 2>&1; then
    { echo "ncu failed for $name:"; tail -n 5 "$tmp/$csv.log"; } >> results/ncu/FAILED.txt
    return 0
  fi
  $ncu_cmd --import "$tmp/$csv.ncu-rep" --csv --page raw > "results/ncu/$csv.csv"
}

profile reduction-sum      reduce
profile softmax-f32        softmax-f32
profile softmax-f16        softmax-f16
profile layernorm-f32      layernorm-f32
profile layernorm-f16      layernorm-f16
profile gemm-v1_naive      gemm-v1
profile gemm-v2_smem_tiled gemm-v2
profile gemm-v3_reg_blocked gemm-v3
profile gemm-v4_tensor_core gemm-v4 --metrics "$tensor_metric"
profile gemm-cublas        gemm-cublas --metrics "$tensor_metric"
profile attention-naive    attention-naive
profile attention-fused    attention-fused

if [ -s results/ncu/FAILED.txt ]; then
  echo "some profiles failed, see results/ncu/FAILED.txt" >&2
else
  rm -f results/ncu/FAILED.txt
fi
uv run --no-project --python 3.13 scripts/ncu_summary.py
