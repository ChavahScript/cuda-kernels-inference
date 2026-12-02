#!/usr/bin/env bash
# TESTING 6: compute-sanitizer on every CUDA test in small-shape mode.
#   scripts/sanitize.sh > results/sanitizer.txt
set -uo pipefail
cs=${COMPUTE_SANITIZER:-compute-sanitizer}
export CK_TEST_SMALL=1
status=0
for t in build/tests/test_*; do
  for tool in memcheck racecheck synccheck initcheck; do
    extra=()
    [ "$tool" = memcheck ] && extra=(--leak-check full)
    summary=$("$cs" --tool "$tool" "${extra[@]}" --error-exitcode 1 "$t" 2>&1 | grep -E 'ERROR SUMMARY|RACECHECK SUMMARY|SKIP' | tail -n 1)
    rc=${PIPESTATUS[0]}
    echo "$(basename "$t") $tool: ${summary:-no summary} (exit $rc)"
    [ "$rc" -ne 0 ] && [ "$rc" -ne 77 ] && status=1
  done
done
exit $status
