"""Where do the values of TensorRT's `decoder` engine leave the CPU's? (SPEC 9, amendment of
2026-12-07; a diagnosis, not a check.)

The `decoder` piece of `trt-split`, with the tensors of TENSORS added as graph outputs, runs once on
the CPU provider (the settings of `cpu`) and once in a TensorRT-only session (the options and
profiles of `trt-split`, its own engine cache), on the same inputs: `en` and `asr` from the
`encoder` and `align` pieces on the CPU, for the first sentence of each text. For every tensor the
relative RMS difference and the largest absolute difference are written. Adding outputs can change
what TensorRT fuses, so the engine is not the one timed; the waveform row says how close it is.

    LD_LIBRARY_PATH=... flock /tmp/gpu-timing.lock uv run --group inference --group trt \
        python -m inference.split_values --out results/locked/trt-split-decoder-values.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from inference import model, run, split

# Stage outputs of the `decoder` piece in graph order: prosody LSTM, F0 branch, F0 at the sample
# rate, harmonic source, its STFT and phase, decoder blocks, generator up-sampling, the spectrum
# before the inverse STFT, the inverse STFT and its normalisation, the waveform.
TENSORS = (
    "/encoder/shared/LSTM_output_0",
    "/encoder/F0.1/pool/ConvTranspose_output_0",
    "/decoder/decoder/generator/f0_upsamp/Resize_output_0",
    "/decoder/decoder/generator/m_source/l_sin_gen/Sin_output_0",
    "/decoder/decoder/generator/m_source/l_tanh/Tanh_output_0",
    "/decoder/decoder/generator/STFT_output_0",
    "/decoder/decoder/generator/Atan_output_0",
    "/decoder/decoder/decode.3/Add_output_0",
    "/decoder/decoder/generator/ups.0/ConvTranspose_output_0",
    "/decoder/decoder/generator/ups.1/ConvTranspose_output_0",
    "/decoder/decoder/generator/conv_post/Conv_output_0",
    "/decoder/decoder/generator/Exp_output_0",
    "/decoder/decoder/generator/istft/stft/ConvTranspose_output_0",
    "/decoder/decoder/generator/istft/stft/ScatterND_output_0",
    "waveform",
)
VALUES_DIR = model.ROOT / "models" / "kokoro-split-values"
VALUES_CACHE = model.ROOT / "models" / "trt-cache-split-values"


def relative_rms(ref: np.ndarray, test: np.ndarray) -> float:
    """RMS of (test - ref) over RMS of ref, in float64; 0 for two zero arrays."""
    ref64, diff = ref.astype(np.float64), test.astype(np.float64) - ref.astype(np.float64)
    num, den = float(np.sqrt(np.mean(diff**2))), float(np.sqrt(np.mean(ref64**2)))
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / den


STFT = "/decoder/decoder/generator/STFT_output_0"  # [1, frames, bins, 2], real and imaginary
PHASE = "/decoder/decoder/generator/Atan_output_0"  # [1, bins, frames], the phase fed onwards


def phase_split(stft_ref: np.ndarray, phase_ref: np.ndarray, phase_test: np.ndarray) -> dict:
    """Largest phase difference over the bins whose CPU STFT is exactly 0 + 0i and over the rest."""
    zero = np.all(stft_ref == 0.0, axis=-1).transpose(0, 2, 1)  # [1, bins, frames]
    diff = np.abs(phase_test.astype(np.float64) - phase_ref.astype(np.float64))

    def largest(mask):
        return float(diff[mask].max()) if mask.any() else 0.0

    return {
        "bins": int(zero.size),
        "zero_bins": int(zero.sum()),
        "max_abs_zero": largest(zero),
        "max_abs_nonzero": largest(~zero),
        "relative_rms_nonzero": relative_rms(phase_ref[~zero], phase_test[~zero]),
    }


def phase_split_by_ratio(stft_ref: np.ndarray, phase_ref: np.ndarray, phase_test: np.ndarray):
    """Largest phase difference where |imag / real| of the CPU STFT is at most 1 and above it."""
    real, imag = stft_ref[..., 0].astype(np.float64), stft_ref[..., 1].astype(np.float64)
    above = (np.abs(imag) > np.abs(real)).transpose(0, 2, 1)  # [1, bins, frames]
    diff = np.abs(phase_test.astype(np.float64) - phase_ref.astype(np.float64))

    def largest(mask):
        return float(diff[mask].max()) if mask.any() else 0.0

    return {
        "bins": int(above.size),
        "bins_ratio_above_1": int(above.sum()),
        "max_abs_ratio_at_most_1": largest(~above),
        "max_abs_ratio_above_1": largest(above),
        "relative_rms_ratio_at_most_1": relative_rms(phase_ref[~above], phase_test[~above]),
        "relative_rms_ratio_above_1": relative_rms(phase_ref[above], phase_test[above]),
    }


def phase_split_by_magnitude(stft_ref, phase_ref, phase_test, fractions=(1e-1, 1e-3, 1e-5)):
    """Phase difference over the bins whose CPU STFT magnitude is at least a fraction of the
    largest magnitude, and over the others, for each fraction."""
    real, imag = stft_ref[..., 0].astype(np.float64), stft_ref[..., 1].astype(np.float64)
    magnitude = np.sqrt(real**2 + imag**2).transpose(0, 2, 1)  # [1, bins, frames]
    diff = np.abs(phase_test.astype(np.float64) - phase_ref.astype(np.float64))
    groups = []
    for fraction in fractions:
        strong = magnitude >= fraction * magnitude.max()
        groups.append(
            {
                "fraction": fraction,
                "bins_at_or_above": int(strong.sum()),
                "max_abs_at_or_above": float(diff[strong].max()) if strong.any() else 0.0,
                "max_abs_below": float(diff[~strong].max()) if (~strong).any() else 0.0,
                "rms_at_or_above": float(np.sqrt(np.mean(diff[strong] ** 2)))
                if strong.any()
                else 0.0,
                "rms_below": float(np.sqrt(np.mean(diff[~strong] ** 2)))
                if (~strong).any()
                else 0.0,
            }
        )
    return groups


def decoder_with_outputs(src: Path, dst: Path) -> list[str]:
    """Copy of the decoder piece with TENSORS as extra outputs; returns the names it found."""
    import onnx

    m = onnx.load(str(src))
    types = {v.name: v.type.tensor_type.elem_type for v in m.graph.value_info}
    types.update({v.name: v.type.tensor_type.elem_type for v in m.graph.output})
    present = {o.name for o in m.graph.output}
    found = []
    for name in TENSORS:
        if name in present:
            found.append(name)
        elif name in types:
            m.graph.output.append(onnx.helper.make_tensor_value_info(name, types[name], None))
            found.append(name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(dst))
    return found


def main(argv: list[str] | None = None) -> int:
    import onnxruntime as ort

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    model.verify_files()
    pieces = split.piece_dir(model.ROOT, "trt-split")
    found = decoder_with_outputs(pieces / "decoder.onnx", VALUES_DIR / "decoder.onnx")

    def cpu(path: Path):
        return ort.InferenceSession(
            str(path), sess_options=model.session_options(), providers=["CPUExecutionProvider"]
        )

    encoder, align = cpu(pieces / "encoder.onnx"), cpu(pieces / "align.onnx")
    dec_cpu = cpu(VALUES_DIR / "decoder.onnx")
    opts = model.session_options()
    for key, value in split.session_config().items():
        opts.add_session_config_entry(key, value)
    dec_trt = ort.InferenceSession(
        str(VALUES_DIR / "decoder.onnx"),
        sess_options=opts,
        providers=[("TensorrtExecutionProvider", split.provider_options("decoder", VALUES_CACHE))],
    )
    for session in (encoder, align, dec_cpu, dec_trt):
        session.disable_fallback()
    rows = []
    prepared = run.prepare(model.load_texts(), model.load_vocab(), model.load_voice())
    for item in prepared:
        feed = item["feeds"][0]
        durations, d_t, t_en = encoder.run(None, feed)
        en, asr = align.run(None, {"durations": durations, "d_t": d_t, "t_en": t_en})
        dec_feed = {"en": en, "asr": asr, "style": feed["style"]}
        ref = dict(zip(found, dec_cpu.run(found, dec_feed), strict=True))
        got = dict(zip(found, dec_trt.run(found, dec_feed), strict=True))
        for name in found:
            same = ref[name].shape == got[name].shape
            rows.append(
                {
                    "text": item["id"],
                    "tensor": name,
                    "shape": list(ref[name].shape),
                    "relative_rms": relative_rms(ref[name], got[name]) if same else None,
                    "max_abs": float(np.max(np.abs(got[name] - ref[name]))) if same else None,
                }
            )
            print(json.dumps(rows[-1]), flush=True)
        if STFT in found and PHASE in found:
            rows.append(
                {"text": item["id"], "phase_split": phase_split(ref[STFT], ref[PHASE], got[PHASE])}
            )
            rows[-1]["phase_by_ratio"] = phase_split_by_ratio(ref[STFT], ref[PHASE], got[PHASE])
            rows[-1]["phase_by_magnitude"] = phase_split_by_magnitude(
                ref[STFT], ref[PHASE], got[PHASE]
            )
            rows[-1]["phase_split"]["zero_bins_trt"] = int(np.all(got[STFT] == 0.0, axis=-1).sum())
            print(json.dumps(rows[-1]), flush=True)
    result = {
        "meta": {
            "command": "python -m inference.split_values " + " ".join(argv or sys.argv[1:]),
            "git": os.environ.get("CK_GIT", "[X]"),
            "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ort_version": ort.__version__,
            "decoder_sha256": model.sha256_file(pieces / "decoder.onnx"),
            "providers": {"cpu": dec_cpu.get_providers(), "trt": dec_trt.get_providers()},
            "missing": [name for name in TENSORS if name not in found],
            "clocks": model.gpu_clocks(),
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
