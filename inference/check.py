"""Output check: GPU audio against CPU audio within the SPEC 9 tolerance.

    uv run --group inference python -m inference.check --out results/inference-check.json

Reads the waveforms that inference.run kept in inference/out/ and the results files
results/inference-{cpu,cuda,trt}.json. Thresholds are fixed in SPEC 9 and are not read from
anywhere else: SNR >= 30 dB (rule A), log-mel distance <= 1.5 x cpu-vs-cpu + 0.1 dB (rule B).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from inference import metrics, model

SNR_MIN_DB = 30.0
RULE_B_FACTOR = 1.5
RULE_B_OFFSET_DB = 0.1
N_MELS, N_FFT, HOP = 80, 1024, 256


def snr_db(reference: np.ndarray, test: np.ndarray) -> float:
    """10 log10( sum(ref^2) / sum((test - ref)^2) ), in float64. Infinite if identical."""
    ref, tst = reference.astype(np.float64), test.astype(np.float64)
    noise = float(np.sum((tst - ref) ** 2))
    if noise == 0.0:
        return float("inf")
    return 10.0 * np.log10(float(np.sum(ref**2)) / noise)


def mel_filterbank(sample_rate: int = metrics.SAMPLE_RATE) -> np.ndarray:
    """Triangular HTK-mel filters, 0 Hz to Nyquist, shape [N_MELS, N_FFT // 2 + 1]."""

    def to_mel(hz):
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    def to_hz(mel):
        return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)

    edges = to_hz(np.linspace(0.0, to_mel(sample_rate / 2), N_MELS + 2))
    freqs = np.linspace(0.0, sample_rate / 2, N_FFT // 2 + 1)
    bank = np.zeros((N_MELS, len(freqs)))
    for m in range(N_MELS):
        lo, mid, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (freqs - lo) / (mid - lo)
        down = (hi - freqs) / (hi - mid)
        bank[m] = np.maximum(0.0, np.minimum(up, down))
    return bank


def log_mel(samples: np.ndarray) -> np.ndarray:
    """20 log10(max(mel magnitude, 1e-5)), shape [frames, N_MELS]. No centre padding."""
    x = samples.astype(np.float64)
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    n_frames = 1 + (len(x) - N_FFT) // HOP
    window = np.hanning(N_FFT + 1)[:-1]  # periodic Hann
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    mag = np.abs(np.fft.rfft(x[idx] * window, axis=1))
    return 20.0 * np.log10(np.maximum(mag @ mel_filterbank().T, 1e-5))


def logmel_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of the two log-mel spectrograms, in dB. Equal lengths."""
    return float(np.mean(np.abs(log_mel(a) - log_mel(b))))


def load_wave(provider: str, text_id: str, k: int) -> np.ndarray:
    return np.load(model.OUT_DIR / f"{provider}-{text_id}-r{k}.npy")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=model.ROOT / "results")
    args = ap.parse_args(argv)

    runs = {}
    for name in model.PROVIDERS:
        path = args.results / f"inference-{name}.json"
        if path.is_file():
            runs[name] = json.loads(path.read_text())
    if "cpu" not in runs or runs["cpu"].get("status") != "ok":
        raise SystemExit("results/inference-cpu.json is missing; run inference.run --provider cpu")
    texts = [row["text"] for row in runs["cpu"]["rows"]]
    cpu_tokens = {row["text"]: row["tokens_sha256"] for row in runs["cpu"]["rows"]}

    # T8.1: determinism of cpu, from the two kept passes.
    determinism = {}
    for t in texts:
        a, b = load_wave("cpu", t, 0), load_wave("cpu", t, 1)
        determinism[t] = {
            "bitwise_equal": bool(a.shape == b.shape and np.array_equal(a, b)),
            "samples": [len(a), len(b)],
            "logmel_distance_db": logmel_distance(a, b) if len(a) == len(b) else None,
        }
    rule = "A" if all(d["bitwise_equal"] for d in determinism.values()) else "B"
    random_ops = [
        op for op in model.graph_ops(model.MODEL_DIR / "onnx" / "model.onnx") if "Random" in op
    ]

    providers = {}
    for name in ("cuda", "trt"):
        run = runs.get(name)
        if run is None or run.get("status") != "ok":
            continue
        per_text = []
        for row in run["rows"]:
            t = row["text"]
            cpu, gpu = load_wave("cpu", t, 0), load_wave(name, t, 0)
            entry = {
                "text": t,
                "tokens_equal": row["tokens_sha256"] == cpu_tokens[t],  # T8.6
                "samples_cpu": len(cpu),
                "samples_gpu": len(gpu),
                "samples_equal": len(cpu) == len(gpu),
            }
            if entry["samples_equal"]:
                entry["snr_db"] = snr_db(cpu, gpu)
                entry["logmel_distance_db"] = logmel_distance(cpu, gpu)
                spread = determinism[t]["logmel_distance_db"]
                if rule == "A":
                    entry["pass"] = entry["snr_db"] >= SNR_MIN_DB
                else:
                    entry["cpu_vs_cpu_logmel_db"] = spread
                    limit = RULE_B_FACTOR * spread + RULE_B_OFFSET_DB
                    entry["limit_db"] = limit
                    entry["pass"] = entry["logmel_distance_db"] <= limit
            else:
                entry["pass"] = False
            entry["pass"] = bool(entry["pass"] and entry["tokens_equal"])
            per_text.append(entry)
        first_ok = (
            run["providers_used"][0]
            == {
                "cuda": "CUDAExecutionProvider",
                "trt": "TensorrtExecutionProvider",
            }[name]
        )  # T8.4
        providers[name] = {
            "valid": bool(first_ok and all(e["pass"] for e in per_text)),
            "providers_used": run["providers_used"],
            "per_text": per_text,
        }

    result = {
        "meta": {
            "command": "python -m inference.check " + " ".join(argv or sys.argv[1:]),
            "git": os.environ.get("CK_GIT", "[X]"),
            "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "thresholds": {
                "snr_min_db": SNR_MIN_DB,
                "rule_b": f"logmel <= {RULE_B_FACTOR} x cpu-vs-cpu + {RULE_B_OFFSET_DB} dB",
            },
        },
        "rule": rule,
        "random_ops": random_ops,
        "cpu_determinism": determinism,
        "providers": providers,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"wrote {args.out}: rule {rule}, "
        + ", ".join(f"{n} valid={p['valid']}" for n, p in providers.items())
    )
    return 0 if all(p["valid"] for p in providers.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
