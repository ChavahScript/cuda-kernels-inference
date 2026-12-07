"""Output check, rule C (SPEC 9, amendment of 2026-12-02): phase-insensitive.

    # step 1, CPU against CPU: sets the thresholds
    uv run --group inference --group asr python -m inference.check_c cpu \
        --out results/inference-check-c-cpu.json
    # step 2, each GPU provider against the CPU audio, with those thresholds
    uv run --group inference --group asr python -m inference.check_c gpu \
        --out results/inference-check-c.json

Rule C holds for a provider and a text when all three parts hold:
  (a) log-mel distance to the CPU audio <= MEL_FACTOR x the largest CPU-versus-CPU distance;
  (b) word error rate between the two transcripts <= the largest CPU-versus-CPU rate + WER_MARGIN;
  (c) the durations differ by at most 1 %.
The thresholds come only from the CPU-versus-CPU file and the two constants below, which were
written into SPEC 9 before any CPU-versus-GPU number was computed under this rule.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from inference import check, model

MEL_FACTOR = 2.0
WER_MARGIN = 0.02
DURATION_TOLERANCE = 0.01
ASR_MODEL = "small.en"
ASR_SETTINGS = {
    "beam_size": 5,
    "temperature": 0.0,
    "condition_on_previous_text": False,
    "language": "en",
    "vad_filter": False,
}
CPU_FILE = "inference-check-c-cpu.json"
VARIANTS = (
    "cpu_1_thread",
    "cpu_2_threads",
    "cpu_no_graph_optimisation",
    "cpu_basic_graph_optimisation",
)


def normalize(text: str) -> list[str]:
    """Lower case, apostrophes kept, every other non-alphanumeric run is a word break."""
    return re.sub(r"[^a-z0-9']+", " ", text.lower()).split()


def word_error_rate(reference: list[str], hypothesis: list[str]) -> float:
    """Word-level edit distance divided by the reference length (0 for two empty lists)."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    prev = list(range(len(hypothesis) + 1))
    for i, r in enumerate(reference, 1):
        cur = [i]
        for j, h in enumerate(hypothesis, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(reference)


def duration_difference(n_ref: int, n_test: int) -> float:
    """Relative duration difference |test - ref| / ref."""
    return abs(n_test - n_ref) / n_ref


def thresholds(cpu_rows: list[dict]) -> dict:
    """The rule C thresholds from the CPU-versus-CPU rows only."""
    mel = max(r["logmel_distance_db"] for r in cpu_rows)
    wer = max(r["wer"] for r in cpu_rows)
    return {
        "logmel_max_db": MEL_FACTOR * mel,
        "wer_max": wer + WER_MARGIN,
        "duration_max_rel": DURATION_TOLERANCE,
        "cpu_vs_cpu_max_logmel_db": mel,
        "cpu_vs_cpu_max_wer": wer,
        "mel_factor": MEL_FACTOR,
        "wer_margin": WER_MARGIN,
    }


_asr = None


def to_16k(samples: np.ndarray) -> np.ndarray:
    """24 kHz to 16 kHz by cutting the spectrum (exact band-limited resampling), float32."""
    n_out = len(samples) * 2 // 3
    spec = np.fft.rfft(samples.astype(np.float64))[: n_out // 2 + 1]
    return (np.fft.irfft(spec, n_out) * (n_out / len(samples))).astype(np.float32)


def transcribe(samples: np.ndarray, scratch: Path) -> str:
    """Speech to text with faster-whisper on the CPU (fp32); audio resampled to 16 kHz."""
    global _asr
    from faster_whisper import WhisperModel  # imported late: only the check needs it

    if _asr is None:
        _asr = WhisperModel(ASR_MODEL, device="cpu", compute_type="float32")
    segments, _ = _asr.transcribe(to_16k(samples), **ASR_SETTINGS)
    return " ".join(s.text.strip() for s in segments)


def _meta(argv: list[str] | None) -> dict:
    return {
        "command": "python -m inference.check_c " + " ".join(argv or sys.argv[1:]),
        "git": os.environ.get("CK_GIT", "[X]"),
        "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asr": {
            "package": "faster-whisper",
            "model": ASR_MODEL,
            "device": "cpu",
            "compute_type": "float32",
            **ASR_SETTINGS,
        },
    }


def _compare(ref: np.ndarray, test: np.ndarray, ref_words: list[str], test_text: str) -> dict:
    words = normalize(test_text)
    row = {
        "samples_ref": len(ref),
        "samples_test": len(test),
        "duration_diff_rel": duration_difference(len(ref), len(test)),
        "transcript": test_text,
        "wer": word_error_rate(ref_words, words),
    }
    row["logmel_distance_db"] = (
        check.logmel_distance(ref, test) if len(ref) == len(test) else _padded_mel(ref, test)
    )
    return row


def _padded_mel(a: np.ndarray, b: np.ndarray) -> float:
    """Different lengths: zero-pad the shorter one to the longer (distance is then large)."""
    n = max(len(a), len(b))
    return check.logmel_distance(np.pad(a, (0, n - len(a))), np.pad(b, (0, n - len(b))))


def run_cpu(args, argv) -> int:
    import onnxruntime as ort

    from inference import run

    model.verify_files()
    prepared = run.prepare(model.load_texts(), model.load_vocab(), model.load_voice())
    model_path = model.MODEL_DIR / "onnx" / "model.onnx"
    levels = {
        "cpu_1_thread": (1, ort.GraphOptimizationLevel.ORT_ENABLE_ALL),
        "cpu_2_threads": (2, ort.GraphOptimizationLevel.ORT_ENABLE_ALL),
        "cpu_no_graph_optimisation": (4, ort.GraphOptimizationLevel.ORT_DISABLE_ALL),
        "cpu_basic_graph_optimisation": (4, ort.GraphOptimizationLevel.ORT_ENABLE_BASIC),
    }
    scratch = args.scratch
    ref_text, ref_words, rows, variants = {}, {}, [], {}
    for item in prepared:
        t = item["id"]
        ref_text[t] = transcribe(check.load_wave("cpu", t, 0), scratch)
        ref_words[t] = normalize(ref_text[t])
    for name in VARIANTS:
        threads, level = levels[name]
        opts = model.session_options()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = level
        session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        variants[name] = []
        for item in prepared:
            t = item["id"]
            _, _, waves = run.run_text(session, item["feeds"])
            test = np.concatenate(waves)
            ref = check.load_wave("cpu", t, 0)
            row = {
                "variant": name,
                "text": t,
                **_compare(ref, test, ref_words[t], transcribe(test, scratch)),
                "snr_db": check.snr_db(ref, test) if len(ref) == len(test) else None,
            }
            variants[name].append(row)
            rows.append(row)
    result = {
        "meta": _meta(argv),
        "reference_transcripts": ref_text,
        "variants": variants,
        "thresholds": thresholds(rows),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


def run_gpu(args, argv) -> int:
    cpu_file = args.results / CPU_FILE
    if not cpu_file.is_file():
        raise SystemExit(f"{cpu_file} is missing; run `python -m inference.check_c cpu` first.")
    cpu = json.loads(cpu_file.read_text())
    th = cpu["thresholds"]
    providers = {}
    runs = args.runs or args.results  # the run files; the thresholds stay those of args.results
    for name in [p for p in model.PROVIDERS if p != "cpu"]:
        path = runs / f"inference-{name}.json"
        if not path.is_file() or json.loads(path.read_text()).get("status") != "ok":
            continue
        per_text = []
        for t, ref_text in cpu["reference_transcripts"].items():
            ref, test = check.load_wave("cpu", t, 0), check.load_wave(name, t, 0)
            row = {
                "text": t,
                **_compare(ref, test, normalize(ref_text), transcribe(test, args.scratch)),
            }
            row["snr_db"] = check.snr_db(ref, test) if len(ref) == len(test) else None
            row["pass_logmel"] = row["logmel_distance_db"] <= th["logmel_max_db"]
            row["pass_wer"] = row["wer"] <= th["wer_max"]
            row["pass_duration"] = row["duration_diff_rel"] <= th["duration_max_rel"]
            row["pass"] = bool(row["pass_logmel"] and row["pass_wer"] and row["pass_duration"])
            per_text.append(row)
        providers[name] = {"valid": all(r["pass"] for r in per_text), "per_text": per_text}
    result = {
        "meta": _meta(argv),
        "runs": str(runs),
        "rule": "C",
        "thresholds": th,
        "reference_transcripts": cpu["reference_transcripts"],
        "providers": providers,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("cpu", "gpu"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=model.ROOT / "results")
    ap.add_argument("--runs", type=Path, help="folder of the run files (default: --results)")
    ap.add_argument("--scratch", type=Path, default=model.OUT_DIR / "asr-scratch")
    args = ap.parse_args(argv)
    return run_cpu(args, argv) if args.mode == "cpu" else run_gpu(args, argv)


if __name__ == "__main__":
    sys.exit(main())
