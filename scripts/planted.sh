#!/usr/bin/env bash
# TESTING 11: planted bugs. For each patch in tests/planted/: copy the tree to a scratch
# directory, apply the patch, build the test executable, run it, and require that it FAILS.
# One line per bug; exit 1 if a patch does not apply, does not build, or is not caught.
#   scripts/planted.sh > results/planted.txt        (on the GPU host, from the repository root)
# Names given as arguments run only those patches. Each bug gets its own scratch directory under $CK_PLANTED_DIR (default ~/work/planted-scratch);
# nothing is deleted.
set -uo pipefail
root=$PWD
scratch=${CK_PLANTED_DIR:-$HOME/work/planted-scratch}

# patch name : test executable that must catch it (TESTING 11)
cases=(
  "reduce-start-at-1:test_reduce"
  "softmax-no-max:test_softmax"
  "softmax-no-divide:test_softmax"
  "layernorm-one-pass:test_layernorm"
  "gemm-v2-no-sync:test_gemm"
  "gemm-v3-edge-not-zero-filled:test_gemm"
  "gemm-v4-edge-not-zero-filled:test_gemm"
  "gemm-v4-wrong-ldm:test_gemm"
  "attention-no-rescale:test_attention"
  "attention-causal-ge:test_attention"
  "attention-scale-1-over-d:test_attention"
  "softmax-long-no-rescale:test_softmax_long"
  "softmax-long-row-pitch:test_softmax_long"
  "softmax-long-masked-chunk-nan:test_softmax_long"
)
status=0
for entry in "${cases[@]}"; do
  name=${entry%%:*}
  test=${entry##*:}
  if [ "$#" -gt 0 ] && ! printf '%s\n' "$@" | grep -qx "$name"; then continue; fi
  dir=$scratch/$name
  mkdir -p "$dir"
  tar -C "$root" --exclude=./build --exclude=./.venv --exclude=./.git --exclude=./results -cf - . | tar -C "$dir" -xf -
  if ! (cd "$dir" && patch -p1 -s < "$root/tests/planted/$name.patch"); then
    echo "$name: PATCH DOES NOT APPLY"
    status=1
    continue
  fi
  if ! (cd "$dir" && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release > /dev/null &&
        cmake --build build --target "$test" -j4 > build.log 2>&1); then
    echo "$name: BUILD FAILED (see $dir/build.log)"
    status=1
    continue
  fi
  (cd "$dir" && "build/tests/$test" > run.log 2>&1)
  rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "$name: NOT CAUGHT by $test"
    status=1
  else
    echo "$name: caught by $test (exit $rc, $(grep -c '^FAIL' "$dir/run.log") failing checks)"
  fi
done
exit $status
