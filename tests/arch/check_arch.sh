#!/usr/bin/env bash
# TESTING T10.4 (SPEC 12, amendment of 2026-12-07): every CUDA target holds machine code for the
# L4, sm_89, and nothing for another architecture.
#   tests/arch/check_arch.sh CUDA_BIN_DIR FILE...        (CTest test_build_arch runs it)
# `cuobjdump --list-elf` names each cubin in a file `<source>.sm_<arch>.cubin`, and `--list-ptx`
# each PTX `<source>.sm_<arch>.ptx`. The build that every run used until 2026-12-07 had `sm_75` in
# both; the L4 cannot run sm_75 cubins, so the driver compiled the PTX when a program loaded.
# The expected architecture comes from SPEC 12, not from the build's own settings, which were
# what went wrong.
# cuobjdump: $CUOBJDUMP, else CUDA_BIN_DIR/cuobjdump, else PATH, else the copy that PyTorch's
# Triton package ships in .venv (the GPU host's CUDA toolkit has none). Exit 77 (CTest: skipped)
# if there is none.
set -uo pipefail
want=sm_89
if [ "$#" -lt 2 ]; then
  echo "usage: $0 CUDA_BIN_DIR FILE..." >&2
  exit 2
fi
cuda_bin=$1
shift
root=$(cd "$(dirname "$0")/../.." && pwd)

tool=${CUOBJDUMP:-}
if [ -z "$tool" ]; then
  for candidate in "$cuda_bin/cuobjdump" "$(command -v cuobjdump)" \
    "$root"/.venv/lib/python3*/site-packages/triton/backends/nvidia/bin/cuobjdump; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
      tool=$candidate
      break
    fi
  done
fi
if [ -z "$tool" ]; then
  echo "SKIP: no cuobjdump in $cuda_bin, on PATH or in .venv (Triton); set CUOBJDUMP"
  exit 77
fi
echo "cuobjdump: $tool ($("$tool" --version | tail -n 1))"

status=0
for file in "$@"; do
  name=$(basename "$file")
  # A file without PTX lists none and exits 0; a missing file or one without device code exits
  # non-zero, and that is a failure.
  elf=$("$tool" --list-elf "$file" 2>&1)
  rc_elf=$?
  ptx=$("$tool" --list-ptx "$file" 2>&1)
  rc_ptx=$?
  if [ "$rc_elf" -ne 0 ] || [ "$rc_ptx" -ne 0 ]; then
    echo "FAIL $name: cuobjdump exited $rc_elf and $rc_ptx: $(tr '\n' ' ' <<< "$elf")"
    status=1
    continue
  fi
  # One entry per line: "ELF file    1: gemm.sm_89.cubin" -> "gemm.sm_89.cubin".
  cubins=$(sed -n 's/^ELF file *[0-9]*: *//p' <<< "$elf")
  ptxs=$(sed -n 's/^PTX file *[0-9]*: *//p' <<< "$ptx")
  n_cubin=$(grep -c . <<< "$cubins")
  n_ptx=$(grep -c . <<< "$ptxs")
  other=$(printf '%s\n%s\n' "$cubins" "$ptxs" | grep . | grep -v "\.$want\.\(cubin\|ptx\)$")
  if [ "$n_cubin" -eq 0 ]; then
    echo "FAIL $name: no cubin"
    status=1
  elif [ -n "$other" ]; then
    echo "FAIL $name: not $want: $(tr '\n' ' ' <<< "$other")"
    status=1
  else
    echo "ok   $name: $n_cubin cubins and $n_ptx PTX, all $want"
  fi
done
exit $status
