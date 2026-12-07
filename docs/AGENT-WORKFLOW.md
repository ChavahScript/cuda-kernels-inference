# Engineering workflow

The specification, the code, the tests and the documents of this repository were written by AI coding agents (Claude Code sessions), each in a separate session with its own brief, under written rules ([CLAUDE.md](../CLAUDE.md)). The owner chose the project and its scope, set the rules, decides what is merged, studies the code and answers for it. Commit messages carry no co-author line (owner, 2026-12-02); this document is the record of how agents were used.

The problem this workflow addresses: an agent can produce a kernel, its tests and a convincing benchmark that are all wrong in the same way. So the expected values come from the specification and from independent answer keys, never from a run of the code; planted bugs check that the tests can fail; a separate review session reruns everything; and every number rests on a command anybody with an L4 can run.

**State on 2026-12-02: built, measured and reviewed.** Run log: [LOG.md](../LOG.md).

## 1. Roles

| Role | Reads | Writes | What happened |
|---|---|---|---|
| Specification and scaffold | CUDA, cuBLAS, PyTorch and ONNX Runtime documentation | `docs/`, build files, stubs, `scripts/results.py`, CI | done before any kernel existed (commits d058afe to af25372) |
| Kernel builder | SPEC, TESTING, `kernels/ck.h` | `kernels/`, `bench/`, `tests/cuda/`, `tests/py/` (kernel tests), `tests/planted/`, scripts | done (3ffc569 to 500133b). The plan had a separate test-writer session that could not read `kernels/*.cu`; that split did not happen: the kernel session wrote the kernel tests too. See section 2 for what stands in for it. |
| Inference builder | SPEC 9, DATA | `inference/`, its tests | done (dec5c35 to 25d75b2), in parallel with the kernel session, without reading `kernels/` |
| Reviewer | everything | review fixes, `LOG.md`, this file, README notes | one adversarial session after both builders; section 3 |
| Long-row softmax (2026-12-07) | SPEC 2, 6, 7, TESTING | SPEC 14, TESTING 12, `kernels/softmax_long.cu`, its tests, planted bugs and benchmarks, `results/locked/softmax-long*.json` | one session wrote the specification, the tests and the kernel. The tests were committed first and failed against a stub (16a9294); the kernel came after (fbfc07c); its three planted bugs were caught at the first run. No review session has rerun it yet |
| TensorRT transformer block (2026-12-07) | SPEC 2 to 6, 9, INFERENCE, TensorRT and PyTorch documentation | SPEC 15, TESTING 13, `bench/trt_block.py`, its tests and planted bugs, `scripts/planted.sh` (pytest cases), `scripts/results.py` (third table), `results/locked/trt-block*.json` | one session wrote the specification, the tests and the code. A throwaway feasibility run on a tiny block came before the specification (LOG). The tests were committed first and failed against a stub (53e0c0d); the code came after (23bb8ab). Both TensorRT engines fail their output checks, which were fixed before the run, and that is the result. No review session has rerun it yet |
| TensorRT for Kokoro, second attempt (2026-12-07) | SPEC 9, INFERENCE, TensorRT and ONNX Runtime documentation | SPEC 9 amendment of 2026-12-07, TESTING T8.7 to T8.11, `inference/split.py`, `trt_probe.py`, `split_mix.py`, `split_values.py`, the `trt-split` providers in `inference/run.py`, `model.py` and `check_c.py`, `scripts/results.py` (fourth table), `results/locked/inference-*.json` and the files of SPEC 10 for it | one session, boxed at about two hours, wrote the amendment, the tests and the code; a throwaway probe came first (LOG). The tests were committed first and failed against a stub (b380388). Two variants were specified after `trt-split` failed rule C and before they ran, and SPEC says so. All three fail rule C, and that is the result. No review session has rerun it yet |

## 2. Rules that make a result mean something

| Rule | How it works here | What happened |
|---|---|---|
| Specification first | [SPEC.md](SPEC.md) fixes definitions, shapes, answer keys and tolerances (with the reason for each) before any kernel exists | held. Four SPEC/TESTING changes during the build, each in the commit that needed it with the reason: T5.6 (the C API has no `D` argument), T5.7 (one head cannot show causal tile skipping), T7.2 (a read-only kernel is held to a read kernel, not to copy), T7.2 (outputs smaller than L2 are marked `output_fits_l2` and kept out of README) |
| Tests independent of the code | expected values come from SPEC and TESTING, never from a run of the kernel | partly. The same session wrote kernels and tests, so the tests are not independent in authorship. Their expected values are: fp64 host loops, PyTorch in fp64, cuBLAS (checked first, T4.0), and exact integer-valued inputs |
| Exact checks where possible | integer-valued inputs make GEMM, reduction and LayerNorm checks exact, so an indexing error cannot hide inside a tolerance | held |
| Edge shapes | sizes that are not multiples of any tile (`17x33x65`, `127x129x255`, `S = 200, 1000`) | held |
| Mutation checks | the planted bugs of [TESTING 11](TESTING.md#11-planted-bugs-mutation-check), each must be caught | first run caught 9 of 11. The two GEMM edge-tile patches were too weak (they left only one operand unfilled, which no output can see); the patches were fixed, not the tests. Then 11 of 11. Three more for the long-row softmax on 2026-12-07, caught at the first run; 14 of 14 in `results/planted.txt` |
| Sanitizers | memcheck with leak check, racecheck, synccheck, initcheck | clean (`results/sanitizer.txt`), and clean again in the review run |
| Inference output check | GPU audio must match CPU audio; threshold (SNR at least 30 dB) fixed before any run | both CUDA variants fail (10.7 to 23.0 dB); they are labelled NOT VALID and the threshold was not moved. A CPU-only yardstick shows that a different operator fusion alone lands at 25 to 26 dB. Nobody has listened to the audio |
| No silent fallback | a provider that fails must be an error | a first TensorRT attempt produced CUDA numbers under the TensorRT label (ONNX Runtime's `run()` falls back silently). Found by an identical SNR, fixed with `disable_fallback()` and a provider check; TensorRT is recorded as not completed. For the transformer block of SPEC 15, TensorRT runs directly, with no fallback path; every timed row lists the kernels it launched, and a planted bug that returns PyTorch's output under TensorRT's name is caught by that list. For the second Kokoro attempt (SPEC 9, amendment of 2026-12-07), each TensorRT session has no other provider and the CPU fallback off, so a node TensorRT does not take stops session creation |
| Numbers from commands | the README table is generated from `results/` by `scripts/results.py` and checked in CI; unmeasured is `[X]` | held. Each results file names its command and commit in `meta` |
| Benchmarks check their own output | every benchmark checks one output against its key in the same process (`checked`); `results.py` hides an unchecked row | held |
| Locked clocks chosen by a rule | the locked clock (SPEC 6, amendment of 2026-12-06) is picked by a probe-and-step-down rule written before any locked number, not by looking at speeds | held, with one disclosed correction: the power-cap counter turned out to grow at the locked clock, so after the first probe failed (and before any passed) the rule was changed to judge by the throttle reasons in the trace. Eleven levels failed; 810 MHz passed |

## 3. Review: what was found and fixed

One review session after both builders, with access to everything. It rebuilt the tree on the L4 from the Mac repository, reran the CUDA tests, the Python tests and compute-sanitizer, reran the headline benchmarks under the timing lock and compared them with the committed files, and checked every number in README, docs and the proposed résumé lines against `results/`. Details and the rerun figures are in [LOG.md](../LOG.md), "Review".

- The independence gap of section 1 (tests by the kernel session) is recorded here rather than hidden.
- README did not say that the GPU inference rows fail the output check, that TensorRT never ran, or why the reduction row is above 100 % of copy; "What it does not claim" now says all three.
- A proposed résumé line said "output checked against 30 dB SNR", which reads as a pass; it was rewritten to say the check failed.
- The two build logs were merged into `LOG.md`.

## 4. How to reproduce any number

Each results file names the command that wrote it (`meta.command`) and the commit; [SPEC 10](SPEC.md#10-results-files-and-the-commands-that-write-them) lists them all, README gives the build and test commands, and [INFERENCE.md](INFERENCE.md) the inference ones. Timed runs need `flock /tmp/gpu-timing.lock` on a shared host. CI has no GPU: it lints, runs the CPU-only tests, checks the README table against `results/` and compiles the CUDA targets.
