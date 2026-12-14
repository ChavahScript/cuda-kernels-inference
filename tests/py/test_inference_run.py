"""TESTING T8.12: `inference/run.py` with a fake `onnxruntime` module, on any CPU, CI included.

No model files and no onnxruntime: the fake module records what each `InferenceSession` was
given and plays back the providers a test assigns. Every expected value is SPEC 9's:

- the `trt` row of the provider table: if it does not run correctly, the results file records
  `{"status": "not completed", "reason": ...}`;
- the amendment of 2026-12-07, "The `trt-split` provider": one session per piece, with
  `TensorrtExecutionProvider` as its only provider and `session.disable_cpu_ep_fallback` set to 1,
  so that a node TensorRT does not take stops session creation, "and that failure is the result";
  `disable_fallback()` and the provider check of `inference/run.py` "stay on for every session";
  the provider options and profiles, "everything else" at the provider's defaults; the engine
  caches and folders of the two addenda, and `NVIDIA_TF32_OVERRIDE=0` for `trt-split-fp32`;
- the provider check itself (SPEC 9 records `session.get_providers()`; T8.4 wants the provider
  asked for listed first; docs/INFERENCE.md: run.py "fails if the provider list changes during
  the run"); for `cuda`, which has no "not completed" record, a failure is an error
  (docs/AGENT-WORKFLOW.md, "No silent fallback").
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")  # in the dev group; onnxruntime is not needed
run = pytest.importorskip("inference.run")
from inference import model, split  # noqa: E402  (after the skip above)

TRT = "TensorrtExecutionProvider"
CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"
TF32 = "NVIDIA_TF32_OVERRIDE"
PIECES = ("encoder", "align", "decoder")  # SPEC 9's piece table, in the order they run

# SPEC 9, amendment of 2026-12-07: (min, opt, max) shapes of each piece's inputs.
L_SPEC = (3, 64, 512)  # token count L: `input_ids` 3, 64 and 512 ids
F_SPEC = (1, 128, 2048)  # frame count F
PROFILES_SPEC = {
    "encoder": [{"input_ids": (1, n)} for n in L_SPEC],
    "align": [{"durations": (1, n), "d_t": (1, 640, n), "t_en": (1, 512, n)} for n in L_SPEC],
    "decoder": [{"en": (1, 640, n), "asr": (1, 512, n)} for n in F_SPEC],
}
# The options SPEC names; "everything else stays at the provider's defaults".
OPTION_KEYS = {
    "device_id",
    "trt_engine_cache_enable",
    "trt_engine_cache_path",
    "trt_op_types_to_exclude",
    "trt_profile_min_shapes",
    "trt_profile_opt_shapes",
    "trt_profile_max_shapes",
}
CACHE_SPEC = {  # engine caches of the amendment and its two addenda
    "trt-split": "trt-cache-split",
    "trt-split-fp32": "trt-cache-split-fp32",
    "trt-split-sin": "trt-cache-split-sin",
}


# --- the fake onnxruntime ---------------------------------------------------------------------


class FakeOptions:
    """ort.SessionOptions: plain attributes, and the config entries it was given."""

    def __init__(self):
        self.config: dict[str, str] = {}

    def add_session_config_entry(self, key, value):
        self.config[key] = value


class FakeSession:
    """Reports the providers it was assigned; after its first run, `after` if one is given."""

    def __init__(self, piece, providers, after):
        self.piece = piece
        self.providers = list(providers)
        self.after = after
        self.calls: list[str] = []

    def get_providers(self):
        return list(self.providers)

    def disable_fallback(self):
        self.calls.append("disable_fallback")

    def get_inputs(self):
        return [SimpleNamespace(name=n) for n in ("input_ids", "style", "speed")]

    def run(self, output_names, feed):
        self.calls.append("run")
        if self.after is not None:
            self.providers = list(self.after)
        names = output_names or ["waveform"]
        return [np.zeros(2400 if n == "waveform" else 4, np.float32) for n in names]


def fake_onnxruntime(made: list, assign, fail):
    """`assign(piece)` -> (providers, providers after the first run or None); `fail(piece)` ->
    an exception for InferenceSession to raise, or None. The piece is the file's stem (`model`
    for the whole graph)."""
    ort = types.ModuleType("onnxruntime")
    ort.__version__ = "0.0-fake"
    ort.SessionOptions = FakeOptions
    ort.GraphOptimizationLevel = SimpleNamespace(
        ORT_DISABLE_ALL=0, ORT_ENABLE_BASIC=1, ORT_ENABLE_EXTENDED=2, ORT_ENABLE_ALL=99
    )

    def inference_session(path, sess_options=None, providers=None, provider_options=None, **_):
        piece = Path(path).stem
        error = fail(piece)
        if error is not None:
            raise error
        given = []
        for i, entry in enumerate(providers or []):
            if isinstance(entry, tuple | list):
                name, options = entry
            else:
                name, options = entry, (provider_options[i] if provider_options else {})
            given.append((name, dict(options)))
        now, after = assign(piece)
        session = FakeSession(piece, now, after)
        made.append(
            SimpleNamespace(
                path=Path(path),
                piece=piece,
                providers=given,
                config=dict(getattr(sess_options, "config", {})),
                tf32=os.environ.get(TF32),
                session=session,
            )
        )
        return session

    ort.InferenceSession = inference_session
    return ort


def first(name):
    """Every session lists `name` first, then the CPU, as ONNX Runtime reports a TensorRT-only
    session (`providers_used` of results/locked/inference-trt-split.json)."""
    return lambda piece: ([name, CPU], None)


def never(piece):
    return None


@pytest.fixture
def harness(monkeypatch, tmp_path):
    root = tmp_path / "repo"
    monkeypatch.setattr(model, "ROOT", root)
    monkeypatch.setattr(model, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(model, "verify_files", lambda *a, **k: None)
    texts = [{"id": "short", "sentences": [{"phonemes": "ab"}, {"phonemes": "ba"}]}]
    monkeypatch.setattr(model, "load_texts", lambda: texts)
    monkeypatch.setattr(model, "load_vocab", lambda *a, **k: {"a": 1, "b": 2})
    monkeypatch.setattr(model, "load_voice", lambda *a, **k: np.zeros((510, 1, 256), np.float32))
    meta = {"gpu": "fake", "driver": "fake", "cuda": "fake", "clocks": "[X]"}
    monkeypatch.setattr(model, "host_meta", lambda: meta)
    monkeypatch.setattr(model, "gpu_clocks", lambda: "[X]")

    def write_pieces(model_path, out_dir, reduce_sine=False):
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = {}
        for piece in PIECES:
            paths[piece] = out_dir / f"{piece}.onnx"
            paths[piece].write_bytes(piece.encode())
        return paths

    monkeypatch.setattr(split, "write_pieces", write_pieces)
    # main() sets the provider's environment in this process: undo it after each test.
    monkeypatch.setenv(TF32, "set-by-the-test")
    monkeypatch.delenv(TF32)
    made: list = []

    def install(assign, fail=never):
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime(made, assign, fail))

    def main(provider, assign, fail=never):
        install(assign, fail)
        out = tmp_path / f"inference-{provider}.json"
        try:
            outcome = run.main(
                ["--provider", provider, "--out", str(out), "--warmup", "1", "--runs", "2"]
            )
        except Exception as err:  # noqa: BLE001  (an error is one of the outcomes tested)
            outcome = err
        record = json.loads(out.read_text()) if out.exists() else None
        return outcome, record

    return SimpleNamespace(root=root, made=made, install=install, main=main)


def assert_not_completed(record):
    assert record is not None, "no results file"
    assert record["status"] == "not completed"
    assert isinstance(record.get("reason"), str) and record["reason"].strip()


def profile(text: str) -> dict[str, tuple[int, ...]]:
    """ONNX Runtime's profile string `name:1x640x3,...` as {name: shape}."""
    shapes = {}
    for item in text.split(","):
        name, dims = item.split(":")
        shapes[name] = tuple(int(d) for d in dims.split("x"))
    return shapes


# --- create_split_session: TensorRT only, CPU fallback off ------------------------------------


@pytest.mark.parametrize("provider", ["trt-split", "trt-split-fp32", "trt-split-sin"])
def test_create_split_session_is_tensorrt_only(harness, provider):
    """What each piece's InferenceSession is given: SPEC 9's providers, options and entry."""
    harness.install(first(TRT))
    run.create_split_session(provider)
    assert [m.piece for m in harness.made] == list(PIECES)
    for m in harness.made:
        assert m.config.get("session.disable_cpu_ep_fallback") == "1", m.piece
        assert len(m.providers) == 1, m.providers  # TensorRT is the only provider
        name, options = m.providers[0]
        assert name == TRT
        assert set(options) == OPTION_KEYS, m.piece
        assert int(options["device_id"]) == 0
        assert str(options["trt_engine_cache_enable"]).lower() in {"1", "true"}
        cache = harness.root / "models" / CACHE_SPEC[provider]
        assert Path(options["trt_engine_cache_path"]) == cache
        assert options["trt_op_types_to_exclude"] == ""
        lo, opt, hi = PROFILES_SPEC[m.piece]
        assert profile(options["trt_profile_min_shapes"]) == lo, m.piece
        assert profile(options["trt_profile_opt_shapes"]) == opt, m.piece
        assert profile(options["trt_profile_max_shapes"]) == hi, m.piece


def test_split_variants_load_their_pieces(harness):
    """`trt-split-fp32` runs "the same three pieces" as `trt-split`; the pieces of
    `trt-split-sin` "go to `models/kokoro-split-sin/`"."""
    harness.install(first(TRT))
    paths = {}
    for provider in CACHE_SPEC:
        harness.made.clear()
        run.create_split_session(provider)
        paths[provider] = [m.path for m in harness.made]
    assert paths["trt-split-fp32"] == paths["trt-split"]
    sin_dir = harness.root / "models" / "kokoro-split-sin"
    assert all(path.parent == sin_dir for path in paths["trt-split-sin"])
    assert set(paths["trt-split-sin"]).isdisjoint(paths["trt-split"])


TF32_SPEC = [("trt-split", None), ("trt-split-fp32", "0"), ("trt-split-sin", None)]


@pytest.mark.parametrize("provider, value", TF32_SPEC)
def test_tf32_override_is_set_before_the_sessions(harness, provider, value):
    """`trt-split-fp32` runs in a process with `NVIDIA_TF32_OVERRIDE=0`; the others keep
    TensorRT's default."""
    outcome, record = harness.main(provider, first(TRT))
    assert record is not None and record["status"] == "ok", (outcome, record)
    assert harness.made and all(m.tf32 == value for m in harness.made)


# --- main(): fallback off and the provider check on every session -----------------------------


def test_trt_split_runs_with_fallback_disabled_on_every_piece(harness):
    """`disable_fallback()` stays on for every session: each piece's, before it first runs."""
    outcome, record = harness.main("trt-split", first(TRT))
    assert record is not None and record["status"] == "ok", (outcome, record)
    ran = [m for m in harness.made if "run" in m.session.calls]
    assert sorted(m.piece for m in ran) == sorted(PIECES)
    for m in ran:
        calls = m.session.calls
        assert "disable_fallback" in calls[: calls.index("run")], m.piece


@pytest.mark.parametrize("piece", PIECES)
def test_split_piece_with_another_first_provider_is_not_completed(harness, piece):
    """The provider check stays on for every session: one piece on the CUDA provider is enough."""

    def assign(name):
        return ([CUDA, CPU] if name == piece else [TRT, CPU]), None

    outcome, record = harness.main("trt-split", assign)
    assert_not_completed(record)


@pytest.mark.parametrize("after", [[CUDA, CPU], [CPU]], ids=["to-cuda", "to-cpu"])
@pytest.mark.parametrize("piece", PIECES)
def test_split_piece_providers_changing_during_the_run_is_not_completed(harness, piece, after):
    """One piece's session changes its providers after its first call; the other two do not."""

    def assign(name):
        return [TRT, CPU], (after if name == piece else None)

    outcome, record = harness.main("trt-split", assign)
    assert_not_completed(record)


def test_split_piece_that_cannot_be_created_is_not_completed(harness):
    """With the CPU fallback off, a node TensorRT does not take stops session creation."""

    def fail(name):
        if name == "decoder":
            return RuntimeError("fake: TensorRT does not take node /decoder/x")
        return None

    outcome, record = harness.main("trt-split", first(TRT), fail)
    assert_not_completed(record)
    assert "TensorRT does not take node /decoder/x" in record["reason"]


@pytest.mark.parametrize("change", ["first", "during"])
def test_trt_with_another_provider_is_not_completed(harness, change):
    """`trt`: CUDA listed first, or TensorRT first and CUDA after the first call (the silent
    fallback of 2026-12-02, docs/INFERENCE.md)."""

    def assign(name):
        if change == "first":
            return [CUDA, CPU], None
        return [TRT, CUDA, CPU], [CUDA, CPU]

    outcome, record = harness.main("trt", assign)
    assert_not_completed(record)


@pytest.mark.parametrize("change", ["first", "during"])
def test_cuda_with_another_provider_is_an_error(harness, change):
    """`cuda` has no "not completed" record: a failed provider check is an error, never `ok`."""

    def assign(name):
        if change == "first":
            return [CPU], None
        return [CUDA, CPU], [CPU]

    outcome, record = harness.main("cuda", assign)
    assert isinstance(outcome, Exception) or outcome != 0, outcome
    assert record is None or record["status"] != "ok"
