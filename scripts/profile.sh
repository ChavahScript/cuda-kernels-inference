#!/usr/bin/env bash
# SPEC 8: Nsight Compute for every kernel version at its profiling shape. One CSV per version
# in results/ncu/, then results/ncu/summary.json from scripts/ncu_summary.py.
#   flock /tmp/gpu-timing.lock scripts/profile.sh     (from the repository root, after the build)
# bench/profile_kernel.cu runs the kernel once as warm-up and once inside an NVTX range
# "ck_profile"; ncu captures only that range. The binary reports (.ncu-rep) stay in a temporary
# directory and are not committed. NCU="sudo -n /usr/local/cuda-13.5/bin/ncu" if the counters need
# root (ERR_NVGPUCTRPERM); a driver setting is never changed.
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

# DRAM traffic of the captured launches (not in the sections above); T7.2 uses it.
base_metrics=dram__bytes_read.sum,dram__bytes_write.sum

profile() {  # profile <csv name> <profile_kernel name and shape args> [extra metric]
  local csv=$1 kernel_args=$2
  local metrics=$base_metrics${3:+,$3}
  # shellcheck disable=SC2086  # kernel_args is a word list on purpose: "softmax-f32 8192 1024"
  if ! $ncu_cmd --nvtx --nvtx-include "ck_profile/" "${sections[@]}" --metrics "$metrics" --force-overwrite \
        -o "$tmp/$csv" "$exe" $kernel_args > "$tmp/$csv.log" 2>&1; then
    { echo "ncu failed for $kernel_args:"; tail -n 5 "$tmp/$csv.log"; } >> results/ncu/FAILED.txt
    return 0
  fi
  # ncu 13 writes <name>.ncu-repz (compressed); older versions <name>.ncu-rep
  local rep
  rep=$(ls "$tmp/$csv".ncu-rep* | head -n 1)
  $ncu_cmd --import "$rep" --csv --page raw > "results/ncu/$csv.csv"
}

profile reduction-sum      reduce
profile softmax-f32        softmax-f32
profile softmax-f16        softmax-f16
profile layernorm-f32      layernorm-f32
profile layernorm-f16      layernorm-f16
profile gemm-v1_naive      gemm-v1
profile gemm-v2_smem_tiled gemm-v2
profile gemm-v3_reg_blocked gemm-v3
profile gemm-v4_tensor_core gemm-v4 "$tensor_metric"
profile gemm-cublas        gemm-cublas "$tensor_metric"
profile attention-naive    attention-naive
profile attention-fused    attention-fused

# T7.2 (SPEC 7): DRAM traffic of benchmark shapes whose output is smaller than the L2 cache, next
# to the 8192x4096 profile above. dram_bytes_write far below the output size = write-back in L2.
profile dram-softmax-f32-8192x1024   "softmax-f32 8192 1024"
profile dram-softmax-f16-8192x1024   "softmax-f16 8192 1024"
profile dram-layernorm-f32-8192x768  "layernorm-f32 8192 768"
profile dram-layernorm-f32-8192x1024 "layernorm-f32 8192 1024"

if [ -s results/ncu/FAILED.txt ]; then
  echo "some profiles failed, see results/ncu/FAILED.txt" >&2
else
  rm -f results/ncu/FAILED.txt
fi
${PYTHON:-python3} scripts/ncu_summary.py  # standard library only
