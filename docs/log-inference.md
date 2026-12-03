# Log: inference

Kept by the inference builder (SPEC 9). One entry per working step: date, commit, what was done, what failed, which command produced which results file. The reviewer merges this file into `LOG.md`.

## 2026-12-02, Mac side, commits dec5c35 and 172c5f6

- Wrote `inference/metrics.py` (sentence split, tokenisation with padding, RTF, audio s per s, dollars per audio hour, median/min/max, node-placement parser) and its tests (`tests/py/test_inference_metrics.py`, T8.5). 14 Python tests pass on the Mac; `ruff check` and `ruff format` are clean.
- Wrote `inference/model.py` (file hash check, vocabulary, voice array, provider lists, session options, graph operator scan), `inference/fetch_model.sh`, `inference/g2p.py`, `inference/run.py`, `inference/check.py` (SNR, log-mel distance, rules A and B) and `tests/py/test_inference_check.py`.
- Added `onnx` to the `inference` dependency group: the only way to list `Random*` operators of the graph (SPEC 9 rule A or B) without reading protobuf by hand. Used by `inference/check.py` only.
- The GPU host did not resolve (`ssh gpu` reports hostname `none`: the machine was still being started). Tried every ~10 minutes.

## 2026-12-02/03, GPU host

- Host came up after about 75 minutes. No `uv` on it: installed with `pip install --user uv` (Python package). `ssh gpu` work in `~/work/cuda-inference`, copied with rsync from the Mac.
- `inference/fetch_model.sh`: revision `1939ad2a8e416c0acfeecc08a694d14ef25f2231`; hashes in `docs/DATA.md` and `inference/SHA256SUMS`. Graph: inputs `input_ids` int64 `[1, sequence_length]`, `style` float32 `[1, 256]`, `speed` float32 `[1]`; output `waveform` float32 `[1, num_samples]`; no `Random*` operator. `config.json` holds only `model_type`; the vocabulary is in `tokenizer.json` (115 entries). DATA.md corrected for that.
- `inference.g2p` with `misaki` 0.9.4: installed `en-core-web-sm` from the spaCy GitHub release (misaki's own installer) in addition to PyPI packages. Deviation from "PyPI only", noted here. Phonemes committed in `inference/texts.json`.
- First `cuda` run (smoke, 2 passes) and the first real `cuda` run were noisy (RTF 0.0384 to 0.0698 in the same run) while other jobs compiled on the host's 4 vCPUs; that file was replaced by a rerun (not committed). The `cpu` row did not show the noise.
- Output check: rule A (CPU bitwise deterministic, no `Random*`). `cuda` SNR 10.7 to 12.9 dB: below the 30 dB of SPEC 9. Added provider `cuda-fp32` (`use_tf32: 0`) to see whether TF32 explains it: SNR 22.6 to 23.0 dB, still below. Added `inference/sensitivity.py` (CPU with one thread; CPU without graph optimisation: 25.4 to 26.3 dB) as a yardstick. Thresholds unchanged; both CUDA rows are labelled not valid by `scripts/results.py`.
- Added the `cuda-fp32` row to `scripts/results.py` (list `PROVIDERS`), regenerated the README table with `scripts/results.py --write README.md`; `--check` passes.
- TensorRT, started 00:05 UTC, stopped about 00:25 UTC: see `docs/INFERENCE.md`. Found that ONNX Runtime's `run()` silently falls back to CUDA/CPU after a provider error; a first TensorRT trial produced CUDA numbers under the TensorRT label (identical SNR 12.26 dB). Fixed in commit ff40487 (`session.disable_fallback()` and a provider check after the run); native TensorRT errors recorded in the result file by 931a1cd. `cuda`, `cuda-fp32` and `trt` files rewritten after the fix.
- Disk: the host disk reached 96 percent (shared uv cache, 41 GB). Cleaned only the three `tensorrt-cu13*` packages from the uv cache (21.7 GiB), nothing else.
- Commits: dec5c35, 172c5f6, 70cf4f4 (hashes, phonemes), 76befe4, 6e22d6c, ff40487, 931a1cd, and the documents commit that follows this entry.
