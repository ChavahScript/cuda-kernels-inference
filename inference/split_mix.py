"""Where does the audio of `trt-split` change? (SPEC 9, amendment of 2026-12-07; a diagnosis, not a
check: no recogniser and no verdict.)

Each piece of the cut runs either on the CPU provider (the settings of `cpu`) or in its TensorRT
session (the settings and engine cache of `trt-split`). For every mix, each text's audio is compared
with the `cpu` audio of the run of 2026-12-03 by rule C's log-mel distance and by SNR.

    LD_LIBRARY_PATH=... flock /tmp/gpu-timing.lock uv run --group inference --group trt \
        python -m inference.split_mix --out results/locked/trt-split-mix.json

The pieces are those that `inference.run --provider trt-split` wrote into `models/kokoro-split/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from inference import check, model, run, split

# One provider per piece, in the order of split.PIECES: the control first, trt-split itself last.
MIXES = (
    ("cpu", "cpu", "cpu"),
    ("trt", "cpu", "cpu"),
    ("trt", "trt", "cpu"),
    ("cpu", "cpu", "trt"),
    ("trt", "trt", "trt"),
)


def mix_name(mix: tuple[str, ...]) -> str:
    return ",".join(
        f"{piece}={where}" for (piece, _, _), where in zip(split.PIECES, mix, strict=True)
    )


def main(argv: list[str] | None = None) -> int:
    import onnxruntime as ort

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    model.verify_files()
    prepared = run.prepare(model.load_texts(), model.load_vocab(), model.load_voice())
    cpu_sessions = {
        piece: ort.InferenceSession(
            str(run.SPLIT_DIR / f"{piece}.onnx"),
            sess_options=model.session_options(),
            providers=["CPUExecutionProvider"],
        )
        for piece, _, _ in split.PIECES
    }
    trt_sessions = run.create_split_session("trt-split").sessions
    for session in [*cpu_sessions.values(), *trt_sessions.values()]:
        session.disable_fallback()
    rows = []
    for mix in MIXES:
        chosen = {
            piece: (trt_sessions if where == "trt" else cpu_sessions)[piece]
            for (piece, _, _), where in zip(split.PIECES, mix, strict=True)
        }
        session = split.SplitSession(chosen)
        for item in prepared:
            _, _, waves = run.run_text(session, item["feeds"])
            test = np.concatenate(waves)
            ref = check.load_wave("cpu", item["id"], 0)
            same = len(ref) == len(test)
            rows.append(
                {
                    "mix": mix_name(mix),
                    "text": item["id"],
                    "samples_ref": len(ref),
                    "samples_test": len(test),
                    "logmel_distance_db": check.logmel_distance(ref, test) if same else None,
                    "snr_db": check.snr_db(ref, test) if same else None,
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    result = {
        "meta": {
            "command": "python -m inference.split_mix " + " ".join(argv or sys.argv[1:]),
            "git": os.environ.get("CK_GIT", "[X]"),
            "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ort_version": ort.__version__,
            "pieces": {
                p: model.sha256_file(run.SPLIT_DIR / f"{p}.onnx") for p, _, _ in split.PIECES
            },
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
