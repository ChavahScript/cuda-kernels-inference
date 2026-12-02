# Engineering workflow

The specification, the code, the tests and the documents of this repository were written by AI coding agents (Claude Code sessions), each in a separate session with its own brief, under written rules. The owner chose the project and its scope, set the rules, decides what is merged and answers for the code. Commit messages carry no co-author line (owner, 2026-12-02); this document is the record of how agents were used.

The problem this workflow addresses: an agent can produce a kernel, its tests and a convincing benchmark that are all wrong in the same way. So no session is asked to confirm its own work, and every number rests on a command anybody with an L4 can run.

**State on 2026-12-02: skeleton.** Only the specification and the scaffold exist. The sections below say what is planned; the reviewer replaces each "planned" with what happened.

## 1. Roles

| Role | Reads | Writes | Must not read | What happened |
|---|---|---|---|---|
| Specification and scaffold | SPEC sources (CUDA, cuBLAS, PyTorch, ONNX Runtime documentation) | `docs/`, build files, stubs, `scripts/results.py` | | done on 2026-12-02 |
| Kernel builder | SPEC, TESTING, `kernels/ck.h` | `kernels/`, `bench/`, `docs/log-kernels.md` | | planned |
| Test writer | SPEC, TESTING, `kernels/ck.h`, `py/ckernels.py` | `tests/` | `kernels/*.cu`, `bench/` | planned |
| Inference builder | SPEC 9, DATA | `inference/`, `docs/log-inference.md` | | planned |
| Reviewer | everything | tests that fail first, then fixes; `LOG.md`; this file | | planned |

## 2. Rules that make a result mean something

| Rule | How it works here | What happened |
|---|---|---|
| Specification first | [SPEC.md](SPEC.md) fixes definitions, shapes, answer keys and tolerances (with the reason for each) before any kernel exists | planned |
| Tests by a different session than the code | expected values come from SPEC and TESTING, never from a run of the kernel | planned |
| Exact checks where possible | integer-valued inputs make GEMM, reduction and LayerNorm checks exact, so an indexing error cannot hide inside a tolerance | planned |
| Independent answer keys | fp64 host loops, PyTorch in fp64, cuBLAS (itself checked first) | planned |
| Mutation checks | planted bugs of [TESTING 11](TESTING.md#11-planted-bugs-mutation-check), each must be caught | planned |
| Sanitizers | memcheck, racecheck, synccheck, initcheck on small shapes | planned |
| Inference output check | GPU audio must match CPU audio within thresholds fixed before any run | planned |
| Numbers from commands | the README table is generated from `results/` and checked in CI; unmeasured is `[X]` | planned |

## 3. What was found and fixed

To be filled by the reviewer from [LOG.md](../LOG.md).

## 4. How to reproduce any number

Each results file names the command that wrote it (`meta.command`) and the commit; [SPEC 10](SPEC.md#10-results-files-and-the-commands-that-write-them) lists them all.
