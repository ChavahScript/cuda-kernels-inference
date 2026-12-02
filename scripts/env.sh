#!/usr/bin/env bash
# Print the machine description of SPEC 10 as JSON: scripts/env.sh > results/env.json
set -euo pipefail
gpu=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -n 1)
nvcc_v=$(nvcc --version | tail -n 1)
cpu=$(lscpu | sed -n 's/^Model name: *//p' | head -n 1)
printf '{\n  "gpu": "%s",\n  "nvcc": "%s",\n  "cpu": "%s",\n  "vcpus": %s,\n  "date": "%s"\n}\n' \
  "$gpu" "$nvcc_v" "$cpu" "$(nproc)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
