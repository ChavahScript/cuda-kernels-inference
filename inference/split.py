"""Kokoro's graph cut at the duration alignment into three pieces (SPEC 9, amendment of
2026-12-07), for the `trt-split` provider of inference/run.py.

`encoder` turns the tokens into durations and features; `align` builds the frames, whose number F
is known only once the durations are computed; `decoder` turns the frames into the waveform. In
`decoder` F is an input dimension, so TensorRT can build it (docs/INFERENCE.md). Each piece runs in
its own ONNX Runtime session with TensorRT as the only provider and the CPU fallback switched off.

The cut names, the frontier of a node prefix and the session settings are pure and tested
anywhere (TESTING T8.7); `write_pieces` needs `onnx`, `SplitSession` an onnxruntime session.
"""

from __future__ import annotations

import math
from pathlib import Path

# Short names of the cut tensors -> their names in the exported graph.
CUTS = {
    "durations": "/encoder/Cast_output_0",  # int64 [1, L], frames per token
    "d_t": "/encoder/Transpose_output_0",  # [1, 640, L], prosody features
    "t_en": "/encoder/text_encoder/Transpose_2_output_0",  # [1, 512, L], text features
    "en": "/encoder/MatMul_output_0",  # d_t times the alignment, [1, 640, F]
    "asr": "/encoder/MatMul_1_output_0",  # t_en times the alignment, [1, 512, F]
}
# (piece, inputs, outputs), in the order they run.
PIECES = (
    ("encoder", ("input_ids", "style", "speed"), ("durations", "d_t", "t_en")),
    ("align", ("durations", "d_t", "t_en"), ("en", "asr")),
    ("decoder", ("en", "asr", "style"), ("waveform",)),
)
# Process environment of each provider: TF32 off for `trt-split-fp32` (addendum of 2026-12-07);
# TensorRT reads the variable when it builds an engine.
ENVIRONMENT = {
    "trt-split": {},
    "trt-split-fp32": {"NVIDIA_TF32_OVERRIDE": "0"},
    "trt-split-sin": {},
}
# The harmonic source's sine, whose argument (a running phase) grows large; `trt-split-sin` reduces
# it to [-pi, pi] first (second addendum of 2026-12-07).
SINE_NODE = "/decoder/decoder/generator/m_source/l_sin_gen/Sin"
SINE_REDUCED = ("trt-split-sin",)
# (min, opt, max) of the token count L and the frame count F: one TensorRT profile per piece.
L_RANGE = (3, 64, 512)
F_RANGE = (1, 128, 2048)
PROFILES = {
    "encoder": {"input_ids": [(1, n) for n in L_RANGE]},
    "align": {
        "durations": [(1, n) for n in L_RANGE],
        "d_t": [(1, 640, n) for n in L_RANGE],
        "t_en": [(1, 512, n) for n in L_RANGE],
    },
    "decoder": {
        "en": [(1, 640, n) for n in F_RANGE],
        "asr": [(1, 512, n) for n in F_RANGE],
    },
}


def cache_dir(root: Path, provider: str) -> Path:
    """Engine cache of a provider: the environment changes the engines, so each has its own."""
    return root / "models" / provider.replace("trt-split", "trt-cache-split")


def piece_dir(root: Path, provider: str) -> Path:
    """Where a provider's pieces are written: the rewritten graph has its own folder."""
    return root / "models" / ("kokoro-split-sin" if provider in SINE_REDUCED else "kokoro-split")


def frontier(nodes, n: int, final_outputs) -> list[str]:
    """Tensors made by nodes[:n] that a node after them or the graph output reads.

    In the order they are made, without repeats: the outputs of a graph cut after node n - 1.
    `nodes` are ONNX NodeProtos or anything with `input` and `output` lists.
    """
    later = {name for node in nodes[n:] for name in node.input if name}
    final = set(final_outputs)
    found: list[str] = []
    for node in nodes[:n]:
        for name in node.output:
            if name and name not in found and (name in later or name in final):
                found.append(name)
    return found


def profile_string(piece: str, k: int) -> str:
    """ONNX Runtime's profile option for one piece: k = 0, 1, 2 for min, opt, max."""
    return ",".join(
        f"{name}:{'x'.join(str(d) for d in shapes[k])}" for name, shapes in PROFILES[piece].items()
    )


def provider_options(piece: str, cache: Path) -> dict:
    """TensorRT provider options of one piece (SPEC 9, amendment of 2026-12-07)."""
    return {
        "device_id": 0,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache),
        # The default list excludes NonZero, which `decoder` has; nothing may leave TensorRT.
        "trt_op_types_to_exclude": "",
        "trt_profile_min_shapes": profile_string(piece, 0),
        "trt_profile_opt_shapes": profile_string(piece, 1),
        "trt_profile_max_shapes": profile_string(piece, 2),
    }


def provider_lists(cache: Path) -> dict[str, list]:
    """Piece -> its provider list: TensorRT only."""
    return {
        piece: [("TensorrtExecutionProvider", provider_options(piece, cache))]
        for piece, _, _ in PIECES
    }


def session_config() -> dict[str, str]:
    """Session settings of every piece: session creation fails if a node is left to the CPU."""
    return {"session.disable_cpu_ep_fallback": "1"}


def _rename(graph, names: dict[str, str]) -> None:
    for node in graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = names.get(name, name)
        for i, name in enumerate(node.output):
            node.output[i] = names.get(name, name)
    for value in [*graph.input, *graph.output, *graph.value_info]:
        value.name = names.get(value.name, value.name)


def reduce_sine_argument(model, node_name: str) -> None:
    """Sin(x) -> Sin(r), r = (x - k*C1) - k*C2, k = round(x / 2 pi), in place.

    C1 = 6.28125 is exact in fp32 and C2 = 2 pi - C1, so r = x - 2 pi k exactly in real
    arithmetic and the sine sees an argument in about [-pi, pi]; TESTING T8.10 bounds the fp32
    difference.
    """
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    graph = model.graph
    nodes = []
    for node in graph.node:
        copy = onnx.NodeProto()
        copy.CopyFrom(node)
        nodes.append(copy)
    index = next(i for i, node in enumerate(nodes) if node.name == node_name)
    x, p = nodes[index].input[0], f"{node_name}_reduce"
    constants = {"inv_2pi": 1.0 / (2.0 * math.pi), "c1": 6.28125, "c2": 2.0 * math.pi - 6.28125}
    for name, value in constants.items():
        graph.initializer.append(
            numpy_helper.from_array(np.array(value, np.float32), f"{p}/{name}")
        )
    reduction = [
        helper.make_node("Mul", [x, f"{p}/inv_2pi"], [f"{p}/q"], name=f"{p}/Mul_q"),
        helper.make_node("Round", [f"{p}/q"], [f"{p}/k"], name=f"{p}/Round"),
        helper.make_node("Mul", [f"{p}/k", f"{p}/c1"], [f"{p}/k_c1"], name=f"{p}/Mul_c1"),
        helper.make_node("Sub", [x, f"{p}/k_c1"], [f"{p}/r1"], name=f"{p}/Sub_c1"),
        helper.make_node("Mul", [f"{p}/k", f"{p}/c2"], [f"{p}/k_c2"], name=f"{p}/Mul_c2"),
        helper.make_node("Sub", [f"{p}/r1", f"{p}/k_c2"], [f"{p}/r"], name=f"{p}/Sub_c2"),
    ]
    nodes[index].input[0] = f"{p}/r"
    nodes[index:index] = reduction
    del graph.node[:]
    graph.node.extend(nodes)


def write_pieces(model_path: Path, out_dir: Path, reduce_sine: bool = False) -> dict[str, Path]:
    """Cut the graph into the three pieces, rename the cut tensors, write `<piece>.onnx`.

    With `reduce_sine`, the decoder's SINE_NODE gets the rewrite of `reduce_sine_argument`.
    """
    import onnx
    import onnx.utils

    out_dir.mkdir(parents=True, exist_ok=True)
    short = {graph_name: name for name, graph_name in CUTS.items()}
    paths = {}
    for piece, inputs, outputs in PIECES:
        raw = out_dir / f"{piece}.raw.onnx"
        onnx.utils.extract_model(
            str(model_path),
            str(raw),
            [CUTS.get(n, n) for n in inputs],
            [CUTS.get(n, n) for n in outputs],
            check_model=False,
        )
        model = onnx.load(str(raw))
        _rename(model.graph, short)
        if reduce_sine and piece == "decoder":
            reduce_sine_argument(model, SINE_NODE)
        path = out_dir / f"{piece}.onnx"
        onnx.save(model, str(path))
        raw.unlink()
        paths[piece] = path
    return paths


class SplitSession:
    """The three piece sessions behind the interface of one session that inference/run.py uses.

    `run` calls them in sequence; the tensors between them come back to the host as numpy arrays
    and go in again, inside the caller's timed call.
    """

    def __init__(self, sessions: dict):
        if list(sessions) != [piece for piece, _, _ in PIECES]:
            raise ValueError(f"need the sessions of {[p for p, _, _ in PIECES]}")
        self.sessions = sessions

    def run(self, output_names, feed: dict) -> list:
        values = dict(feed)
        for piece, inputs, outputs in PIECES:
            result = self.sessions[piece].run(list(outputs), {k: values[k] for k in inputs})
            values.update(zip(outputs, result, strict=True))
        return [values[name] for name in (output_names or ["waveform"])]

    def get_providers(self) -> list[str]:
        """The providers of the three sessions, in order, without repeats."""
        found: list[str] = []
        for session in self.sessions.values():
            for name in session.get_providers():
                if name not in found:
                    found.append(name)
        return found

    def providers_by_piece(self) -> dict[str, list[str]]:
        return {piece: s.get_providers() for piece, s in self.sessions.items()}

    def get_inputs(self):
        return self.sessions["encoder"].get_inputs()

    def disable_fallback(self) -> None:
        for session in self.sessions.values():
            session.disable_fallback()
