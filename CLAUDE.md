# Rules for coding agents in this repository

Read this file, then the parts of [docs/SPEC.md](docs/SPEC.md) and [docs/TESTING.md](docs/TESTING.md) that your task names. How the work is split between sessions is in [docs/AGENT-WORKFLOW.md](docs/AGENT-WORKFLOW.md).

## 1. The specification is the law

- `docs/SPEC.md` says what every kernel and script must do; `docs/TESTING.md` says what is checked and what must come out. Cite the section in code and tests where it helps a reader.
- If code and specification disagree, find out which is wrong. If it is the specification, change it in the same commit and say why. Section numbers never change.
- Never change an expected value or a tolerance to make a test pass. Tests come from SPEC and TESTING, not from the code; the session that writes a kernel does not write its tests.
- Clear code beats clever code: named tile constants, one comment per stage, no macros that hide indexing.
- Cut scope before correctness, and write what was cut into `docs/PLAN.md`, "Not done".
- An unmeasured number is `[X]`; a fact still to confirm on the machine is `CHECK:`. Never invent, round up or tune a number after seeing it. Failed runs are kept and said.

## 2. The GPU host

- Reached only as `ssh gpu`. Work in `~/work/<your label>`, copied with rsync. The Mac repository is the source of truth; commit on the Mac.
- Every timed or profiled run: `flock /tmp/gpu-timing.lock <command>`.
- Never stop, reboot or reconfigure the machine (firewall, SSH, idle timer, driver settings). No cloud-provider commands.
- Downloads on the host: Python packages and the model files of `docs/DATA.md`. Nothing secret goes there.

## 3. Commands

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4
ctest --test-dir build --output-on-failure
scripts/sanitize.sh
uv run pytest -q                       # -m "not gpu" without a GPU
uv run ruff check && uv run ruff format --check
uv run --no-project --python 3.13 scripts/results.py --check README.md
```

## 4. Commits

Small, present tense, plain. Commit only your own paths (`git add -- <paths>`). No co-author lines. Never push or rewrite history.
