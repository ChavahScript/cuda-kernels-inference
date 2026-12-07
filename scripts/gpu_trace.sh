#!/usr/bin/env bash
# Record the GPU's clocks, temperature, power, utilisation and clock-event reasons every 500 ms
# while a command runs (SPEC 6, amendment of 2026-12-06):
#   scripts/gpu_trace.sh OUT.csv command [args...]
# The counters in the last four columns are cumulative microseconds since the driver loaded;
# scripts/gpu_trace.py summarises the file. Exits with the command's exit code.
set -euo pipefail
if [ "$#" -lt 2 ]; then
  echo "usage: $0 OUT.csv command [args...]" >&2
  exit 2
fi
out=$1
shift
query=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu
query+=,clocks_event_reasons.active
query+=,clocks_event_reasons_counters.sw_power_cap,clocks_event_reasons_counters.sw_thermal_slowdown
query+=,clocks_event_reasons_counters.hw_thermal_slowdown,clocks_event_reasons_counters.hw_power_brake_slowdown
mkdir -p "$(dirname "$out")"
nvidia-smi --query-gpu="$query" --format=csv -lms 500 -f "$out" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null || true' EXIT
sleep 1  # at least one sample before the command starts
"$@"
sleep 1  # and one after it ends
