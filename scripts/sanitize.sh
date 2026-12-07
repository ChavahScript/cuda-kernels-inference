#!/usr/bin/env bash
# TESTING 6: compute-sanitizer on every CUDA test in small-shape mode (CK_TEST_SMALL=1).
#   scripts/sanitize.sh > results/sanitizer.txt
# memcheck (with leak check), racecheck and synccheck on every test_<family>, initcheck on
# test_gemm, test_attention and test_softmax_long. One summary line per run; exit 1 if any run reports a problem.
set -uo pipefail
cs=${COMPUTE_SANITIZER:-compute-sanitizer}
export CK_TEST_SMALL=1
status=0
log=$(mktemp)
trap 'rm -f "$log"' EXIT

for t in build/tests/test_*; do
  name=$(basename "$t")
  # Host code only (TESTING T7.5): it makes no CUDA call, so compute-sanitizer has nothing to
  # attach to and stops with "terminated before first instrumented API call".
  if [ "$name" = test_bench_util ]; then continue; fi
  tools="memcheck racecheck synccheck"
  case "$name" in test_gemm | test_attention | test_softmax_long) tools="$tools initcheck" ;; esac
  for tool in $tools; do
    extra=()
    [ "$tool" = memcheck ] && extra=(--leak-check full)
    "$cs" --tool "$tool" "${extra[@]}" --error-exitcode 1 "$t" > "$log" 2>&1
    rc=$?
    summary=$(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY' "$log" | tail -n 1)
    echo "$name $tool: ${summary:-no summary line} (exit $rc)"
    if [ "$rc" -ne 0 ]; then status=1; fi
    if [ "$tool" = racecheck ] && ! grep -q 'RACECHECK SUMMARY: 0 hazards' "$log"; then status=1; fi
    if [ "$tool" != racecheck ] && ! grep -q 'ERROR SUMMARY: 0 errors' "$log"; then status=1; fi
  done
done
exit $status
