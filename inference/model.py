"""Files, vocabulary, voice and sessions of the Kokoro-82M set-up (docs/SPEC.md section 9).

Everything that touches the model directory or ONNX Runtime lives here; the timing loop is in
run.py and the comparison in check.py.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "kokoro"
SUMS_FILE = ROOT / "inference" / "SHA256SUMS"  # committed copy of the table in docs/DATA.md
TEXTS_FILE = ROOT / "inference" / "texts.json"
OUT_DIR = ROOT / "inference" / "out"
PROVIDERS = ("cpu", "cuda", "cuda-fp32", "trt", "trt-split", "trt-split-fp32", "trt-split-sin")
# Provider name -> the execution provider that must come first in session.get_providers().
FIRST_PROVIDER = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "cuda-fp32": "CUDAExecutionProvider",
    "trt": "TensorrtExecutionProvider",
    "trt-split": "TensorrtExecutionProvider",  # every piece's session (inference/split.py)
    "trt-split-fp32": "TensorrtExecutionProvider",
    "trt-split-sin": "TensorrtExecutionProvider",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_files(model_dir: Path = MODEL_DIR, sums_file: Path = SUMS_FILE) -> None:
    """Refuse to continue if a model file is missing or differs from inference/SHA256SUMS."""
    if not sums_file.is_file():
        raise SystemExit(
            f"{sums_file} is missing. Run inference/fetch_model.sh on the GPU host, copy the "
            "hashes into inference/SHA256SUMS and docs/DATA.md, and commit them."
        )
    for line in sums_file.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = model_dir / name.strip()
        if not path.is_file():
            raise SystemExit(f"{path} is missing. Run inference/fetch_model.sh on the GPU host.")
        if sha256_file(path) != expected:
            raise SystemExit(f"{path} differs from inference/SHA256SUMS; fetch the model again.")


def load_vocab(model_dir: Path = MODEL_DIR) -> dict[str, int]:
    """Phoneme character to id, from tokenizer.json (config.json as the fallback)."""
    tokenizer = json.loads((model_dir / "tokenizer.json").read_text())
    vocab = tokenizer.get("model", {}).get("vocab")
    if not vocab:
        vocab = json.loads((model_dir / "config.json").read_text())["vocab"]
    return {str(k): int(v) for k, v in vocab.items()}


def load_voice(model_dir: Path = MODEL_DIR) -> np.ndarray:
    """The af_heart style array, float32 [510, 1, 256]."""
    voice = np.fromfile(model_dir / "voices" / "af_heart.bin", dtype=np.float32)
    return voice.reshape(-1, 1, 256)


def load_texts() -> list[dict]:
    return json.loads(TEXTS_FILE.read_text())["texts"]


def token_ids_sha256(ids_per_sentence: list[list[int]]) -> str:
    """SHA-256 of a text's token ids (TESTING T8.6): int64 little-endian, sentence by sentence."""
    digest = hashlib.sha256()
    for ids in ids_per_sentence:
        digest.update(np.asarray(ids, dtype="<i8").tobytes())
    return digest.hexdigest()


def provider_list(name: str, trt_cache: Path) -> list:
    """ONNX Runtime provider list of SPEC 9 for `cpu`, `cuda` or `trt`."""
    if name == "cpu":
        return ["CPUExecutionProvider"]
    if name == "cuda":
        return [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    if name == "cuda-fp32":
        # Same as `cuda`, but TF32 tensor-core maths is off, so fp32 convolutions and matrix
        # products round like the CPU does. ONNX Runtime turns TF32 on by default.
        return [("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}), "CPUExecutionProvider"]
    if name == "trt":
        trt = {
            "device_id": 0,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(trt_cache),
        }
        return [
            ("TensorrtExecutionProvider", trt),
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]
    if name.startswith("trt-split"):
        raise ValueError("trt-split has one provider list per piece: split.provider_lists")
    raise ValueError(f"unknown provider {name!r}; use one of {PROVIDERS}")


def session_options(verbose: bool = False):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if verbose:
        opts.log_severity_level = 0  # prints the node placement table (see run.py)
    return opts


def graph_ops(model_path: Path) -> list[str]:
    """Operator types of the graph, subgraphs included, sorted and without repeats."""
    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    found: set[str] = set()

    def walk(graph) -> None:
        for node in graph.node:
            found.add(node.op_type)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    walk(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sub in attr.graphs:
                        walk(sub)

    walk(model.graph)
    return sorted(found)


def host_meta() -> dict:
    """GPU, driver, CUDA compiler and clocks, as the other result files record them."""

    def run(cmd: list[str]) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "[X]"

    gpu = run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    name, _, driver = gpu.partition(", ")
    nvcc = run(["bash", "-c", "nvcc --version | tail -n 1"])
    return {"gpu": name, "driver": driver, "cuda": nvcc, "clocks": gpu_clocks()}


def gpu_clocks() -> str:
    query = "clocks.sm,clocks.mem,temperature.gpu,power.draw"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "[X]"
