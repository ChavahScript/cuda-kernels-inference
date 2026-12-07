"""TESTING T8.7 and T8.8: the `trt-split` provider of SPEC 9 (amendment of 2026-12-07).

T8.7 runs anywhere, CI included: the graph cut, the bisection and the session settings, on
hand-made inputs. T8.8 needs the GPU host's model files, `onnx` and `onnxruntime` (the
`inference` group); it skips only when those packages cannot be imported, and with them installed
a missing model fails.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

split = pytest.importorskip("inference.split")
trt_probe = pytest.importorskip("inference.trt_probe")


def _node(inputs, outputs):
    return SimpleNamespace(input=list(inputs), output=list(outputs))


# --- T8.7: pure parts -------------------------------------------------------------------------


def test_frontier_of_a_prefix():
    """Tensors of nodes[:n] that a later node or the graph output reads, in order, no repeats."""
    nodes = [
        _node(["x"], ["a"]),  # 0
        _node(["a"], ["b", "unused"]),  # 1
        _node(["a", "b"], ["c"]),  # 2
        _node(["c", "a"], ["d"]),  # 3
        _node(["d"], ["y"]),  # 4
    ]
    assert split.frontier(nodes, 1, ["y"]) == ["a"]
    assert split.frontier(nodes, 2, ["y"]) == ["a", "b"]
    assert split.frontier(nodes, 3, ["y"]) == ["a", "c"]
    assert split.frontier(nodes, 4, ["y"]) == ["d"]
    assert split.frontier(nodes, 5, ["y"]) == ["y"]
    # A graph output produced early stays an output even if no later node reads it.
    assert split.frontier(nodes, 2, ["y", "b"]) == ["a", "b"]


@pytest.mark.parametrize("first_bad", [2, 3, 17, 99, 100])
def test_first_failure_bisection(first_bad):
    calls = []

    def fails(n):
        calls.append(n)
        return n >= first_bad

    last_ok, first_fail = trt_probe.first_failure(1, 100, fails)
    assert (last_ok, first_fail) == (first_bad - 1, first_bad)
    assert len(calls) <= math.ceil(math.log2(100 - 1))
    assert all(1 < n < 100 for n in calls)  # the two ends are given, never rebuilt


def test_pieces_chain_to_the_waveform():
    available = {"input_ids", "style", "speed"}
    names = []
    for name, inputs, outputs in split.PIECES:
        names.append(name)
        assert set(inputs) <= available, name
        available |= set(outputs)
    assert names == ["encoder", "align", "decoder"]
    assert split.PIECES[-1][2] == ("waveform",)
    # The cut tensors of SPEC 9 (amendment of 2026-12-07), by their names in the graph.
    assert split.CUTS == {
        "durations": "/encoder/Cast_output_0",
        "d_t": "/encoder/Transpose_output_0",
        "t_en": "/encoder/text_encoder/Transpose_2_output_0",
        "en": "/encoder/MatMul_output_0",
        "asr": "/encoder/MatMul_1_output_0",
    }


def test_trt_split_session_settings():
    cache = Path("/tmp/cache")
    assert split.session_config() == {"session.disable_cpu_ep_fallback": "1"}
    opts = {piece: split.provider_options(piece, cache) for piece, _, _ in split.PIECES}
    for options in opts.values():
        assert options["device_id"] == 0
        assert options["trt_engine_cache_enable"] is True
        assert options["trt_engine_cache_path"] == str(cache)
        assert options["trt_op_types_to_exclude"] == ""
    enc, align, dec = opts["encoder"], opts["align"], opts["decoder"]
    assert enc["trt_profile_min_shapes"] == "input_ids:1x3"
    assert enc["trt_profile_opt_shapes"] == "input_ids:1x64"
    assert enc["trt_profile_max_shapes"] == "input_ids:1x512"
    assert align["trt_profile_min_shapes"] == "durations:1x3,d_t:1x640x3,t_en:1x512x3"
    assert align["trt_profile_opt_shapes"] == "durations:1x64,d_t:1x640x64,t_en:1x512x64"
    assert align["trt_profile_max_shapes"] == "durations:1x512,d_t:1x640x512,t_en:1x512x512"
    assert dec["trt_profile_min_shapes"] == "en:1x640x1,asr:1x512x1"
    assert dec["trt_profile_opt_shapes"] == "en:1x640x128,asr:1x512x128"
    assert dec["trt_profile_max_shapes"] == "en:1x640x2048,asr:1x512x2048"
    providers = split.provider_lists(cache)
    assert list(providers) == ["encoder", "align", "decoder"]
    for piece, plist in providers.items():
        assert plist == [("TensorrtExecutionProvider", opts[piece])]


def test_trt_split_is_a_provider_of_run():
    model = pytest.importorskip("inference.model")
    assert "trt-split" in model.PROVIDERS
    assert model.FIRST_PROVIDER["trt-split"] == "TensorrtExecutionProvider"


# --- T8.8: the cut changes no arithmetic (GPU host) -------------------------------------------


def test_pieces_equal_the_whole_graph_on_cpu(tmp_path):
    """T8.8: pieces in sequence, CPU provider, optimisation off == the whole graph, bitwise."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from inference import model, run

    model.verify_files()  # a missing or changed model fails here, it does not skip
    whole_path = model.MODEL_DIR / "onnx" / "model.onnx"
    paths = split.write_pieces(whole_path, tmp_path)
    assert list(paths) == ["encoder", "align", "decoder"]

    def session(path):
        opts = model.session_options()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        cpu = ["CPUExecutionProvider"]
        return ort.InferenceSession(str(path), sess_options=opts, providers=cpu)

    whole = session(whole_path)
    pieces = split.SplitSession({name: session(path) for name, path in paths.items()})
    prepared = run.prepare(model.load_texts(), model.load_vocab(), model.load_voice())
    for item in prepared:
        feed = item["feeds"][0]
        expected = whole.run(None, feed)[0]
        got = pieces.run(None, feed)[0]
        assert got.shape == expected.shape, item["id"]
        assert np.array_equal(got, expected), item["id"]


def test_trt_split_fp32_settings():
    """T8.7, addendum of 2026-12-07: TF32 off through the environment, its own engine cache."""
    assert split.ENVIRONMENT["trt-split"] == {}
    assert split.ENVIRONMENT["trt-split-fp32"] == {"NVIDIA_TF32_OVERRIDE": "0"}
    root = Path("/repo")
    assert split.cache_dir(root, "trt-split") == root / "models" / "trt-cache-split"
    assert split.cache_dir(root, "trt-split-fp32") == root / "models" / "trt-cache-split-fp32"
    model = pytest.importorskip("inference.model")
    assert model.FIRST_PROVIDER["trt-split-fp32"] == "TensorrtExecutionProvider"


def test_mixes_of_the_diagnosis():
    """T8.9: the mixes of inference/split_mix.py, one provider per piece, control first."""
    split_mix = pytest.importorskip("inference.split_mix")
    assert split_mix.MIXES[0] == ("cpu", "cpu", "cpu")
    assert split_mix.MIXES[-1] == ("trt", "trt", "trt")
    assert ("trt", "trt", "cpu") in split_mix.MIXES and ("cpu", "cpu", "trt") in split_mix.MIXES
    assert all(len(m) == 3 and set(m) <= {"cpu", "trt"} for m in split_mix.MIXES)
    assert split_mix.mix_name(("trt", "cpu", "cpu")) == "encoder=trt,align=cpu,decoder=cpu"


def test_trt_split_sin_settings():
    """T8.7, second addendum of 2026-12-07: the rewritten variant's node, folders and cache."""
    root = Path("/repo")
    assert split.SINE_NODE == "/decoder/decoder/generator/m_source/l_sin_gen/Sin"
    assert split.ENVIRONMENT["trt-split-sin"] == {}
    assert split.cache_dir(root, "trt-split-sin") == root / "models" / "trt-cache-split-sin"
    assert split.piece_dir(root, "trt-split") == root / "models" / "kokoro-split"
    assert split.piece_dir(root, "trt-split-fp32") == root / "models" / "kokoro-split"
    assert split.piece_dir(root, "trt-split-sin") == root / "models" / "kokoro-split-sin"
    model = pytest.importorskip("inference.model")
    assert model.FIRST_PROVIDER["trt-split-sin"] == "TensorrtExecutionProvider"


def test_sine_argument_reduction():
    """T8.10: Sin(x) rewritten as Sin(r), r = (x - k*C1) - k*C2, k = round(x / 2 pi), on the CPU
    provider, against sin in fp64 of the same fp32 x, for |x| < 2^17.

    Bound: k <= 2^17 / 2 pi < 20861; C2 = 2 pi - 6.28125 stored in fp32 is off by at most
    2^-33, so k*C2 is off by at most 2.5e-6 before rounding; k*C2 < 40.4 is rounded by at most
    2^-19 = 1.9e-6; k*C1 and x - k*C1 are exact; the CPU's sin is good to about 1e-7 on [-4, 4].
    Together below 5e-6, so 1e-5 is the test's limit.
    """
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    node = helper.make_node("Sin", ["x"], ["y"], name=split.SINE_NODE)
    graph = helper.make_graph(
        [node],
        "sine",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    split.reduce_sine_argument(model, split.SINE_NODE)
    onnx.checker.check_model(model)
    ops = [n.op_type for n in model.graph.node]
    assert ops.count("Sin") == 1 and "Round" in ops
    x = np.random.default_rng(13010).uniform(-(2.0**17), 2.0**17, 100_000).astype(np.float32)
    x[:4] = [0.0, np.pi, -np.pi, 2.0**17 - 1]
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = session.run(None, {"x": x})[0]
    assert np.max(np.abs(got.astype(np.float64) - np.sin(x.astype(np.float64)))) <= 1e-5


def test_decoder_value_comparison():
    """T8.11: relative RMS difference of inference/split_values.py, and its tensor list."""
    np = pytest.importorskip("numpy")
    split_values = pytest.importorskip("inference.split_values")
    ref = np.array([3.0, -4.0, 0.0, 0.0])  # RMS 2.5
    assert split_values.relative_rms(ref, ref) == 0.0
    assert split_values.relative_rms(ref, ref + 0.5) == pytest.approx(0.2)  # RMS 0.5 / 2.5
    assert split_values.relative_rms(np.zeros(3), np.zeros(3)) == 0.0
    assert split_values.relative_rms(np.zeros(3), np.ones(3)) == float("inf")
    names = split_values.TENSORS
    assert names[-1] == "waveform" and len(set(names)) == len(names)


def test_phase_split_at_zero_bins():
    """T8.11: the phase difference split between STFT bins that are exactly 0 + 0i on the CPU
    and the others. STFT output [1, frames, bins, 2]; phase [1, bins, frames]."""
    np = pytest.importorskip("numpy")
    split_values = pytest.importorskip("inference.split_values")
    stft = np.zeros((1, 2, 2, 2))  # frames 2, bins 2
    stft[0, 0, 0] = [1.0, 0.0]  # frame 0, bin 0: non-zero
    stft[0, 1, 1] = [0.0, 2.0]  # frame 1, bin 1: non-zero; the other two bins are exactly zero
    ref = np.array([[[0.0, 1.0], [2.0, 1.5]]])  # [1, bins, frames]
    test = ref.copy()
    test[0, 0, 0] += 0.3  # non-zero bin (bin 0, frame 0)
    test[0, 0, 1] += 3.0  # zero bin (bin 0, frame 1)
    got = split_values.phase_split(stft, ref, test)
    assert got["zero_bins"] == 2 and got["bins"] == 4
    assert got["max_abs_nonzero"] == pytest.approx(0.3)
    assert got["max_abs_zero"] == pytest.approx(3.0)


def test_phase_split_by_ratio():
    """T8.11: the phase difference split at |imag / real| = 1 of the CPU STFT."""
    np = pytest.importorskip("numpy")
    split_values = pytest.importorskip("inference.split_values")
    stft = np.zeros((1, 2, 1, 2))  # frames 2, bins 1
    stft[0, 0, 0] = [1.0, 0.5]  # |im / re| = 0.5
    stft[0, 1, 0] = [0.5, 2.0]  # |im / re| = 4
    ref = np.array([[[0.4636, 1.3258]]])  # [1, bins, frames]
    test = ref + np.array([[[0.1, 2.0]]])
    got = split_values.phase_split_by_ratio(stft, ref, test)
    assert got["bins_ratio_above_1"] == 1 and got["bins"] == 2
    assert got["max_abs_ratio_at_most_1"] == pytest.approx(0.1)
    assert got["max_abs_ratio_above_1"] == pytest.approx(2.0)


def test_phase_split_by_magnitude():
    """T8.11: the phase difference split at fixed fractions of the CPU STFT's largest magnitude."""
    np = pytest.importorskip("numpy")
    split_values = pytest.importorskip("inference.split_values")
    stft = np.zeros((1, 3, 1, 2))  # frames 3, bins 1; magnitudes 1, 1e-2, 1e-6
    stft[0, :, 0, 0] = [1.0, 1e-2, 1e-6]
    ref = np.zeros((1, 1, 3))
    test = ref + np.array([[[0.01, 0.5, 3.0]]])
    got = split_values.phase_split_by_magnitude(stft, ref, test)
    assert [g["fraction"] for g in got] == [1e-1, 1e-3, 1e-5]
    assert [g["bins_at_or_above"] for g in got] == [1, 2, 2]
    assert [g["max_abs_at_or_above"] for g in got] == pytest.approx([0.01, 0.5, 0.5])
    assert [g["max_abs_below"] for g in got] == pytest.approx([3.0, 3.0, 3.0])
