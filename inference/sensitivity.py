"""How far apart do two correct CPU runs land? A yardstick for the SPEC 9 thresholds.

    uv run --group inference python -m inference.sensitivity \
        --out results/inference-sensitivity.json

Runs the same tokens through the same model on the CPU provider with a different thread count
and with graph optimisation off, and reports SNR and log-mel distance against the reference
`cpu` waveform that inference.run kept. Only floating-point reordering differs between these
runs, so their SNR shows what "same model, different arithmetic order" looks like for this
network. The SPEC 9 thresholds are not changed by it; it is context for reading the check.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort

from inference import check, model, run

VARIANTS = {
    "cpu_1_thread": {"threads": 1, "level": ort.GraphOptimizationLevel.ORT_ENABLE_ALL},
    "cpu_no_graph_optimisation": {
        "threads": 4,
        "level": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    },
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    model.verify_files()
    prepared = run.prepare(model.load_texts(), model.load_vocab(), model.load_voice())
    model_path = model.MODEL_DIR / "onnx" / "model.onnx"
    result: dict = {
        "meta": {
            "command": "python -m inference.sensitivity " + " ".join(argv or sys.argv[1:]),
            "git": os.environ.get("CK_GIT", "[X]"),
            "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "variants": {},
    }
    for name, v in VARIANTS.items():
        opts = model.session_options()
        opts.intra_op_num_threads = v["threads"]
        opts.graph_optimization_level = v["level"]
        session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        rows = []
        for item in prepared:
            _, _, waves = run.run_text(session, item["feeds"])
            test = np.concatenate(waves)
            ref = check.load_wave("cpu", item["id"], 0)
            same = len(test) == len(ref)
            rows.append(
                {
                    "text": item["id"],
                    "samples_equal": same,
                    "snr_db": check.snr_db(ref, test) if same else None,
                    "logmel_distance_db": check.logmel_distance(ref, test) if same else None,
                }
            )
        result["variants"][name] = rows
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
