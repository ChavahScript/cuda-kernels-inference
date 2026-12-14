"""Time Kokoro-82M on one ONNX Runtime provider and write a results file (SPEC 9).

    flock /tmp/gpu-timing.lock uv run --group inference python -m inference.run \
        --provider {cpu,cuda,trt} --out results/inference-<provider>.json

Protocol: session created once, 3 untimed passes over the whole text set, then 10 timed passes.
Each pass runs every sentence of every text in order, one model call per sentence. The waveforms
of the first two timed passes are kept in inference/out/ for inference/check.py.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import tempfile
import time
import wave
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from inference import metrics, model, split

EXPECTED_INPUTS = {"input_ids", "style", "speed"}
KEPT_PASSES = 2  # waveforms of these timed passes go to inference/out/ (check.py needs two)
SPLIT_DIR = split.piece_dir(model.ROOT, "trt-split")  # the pieces of `trt-split` (SPEC 9)


def prepare(texts: list[dict], vocab: dict[str, int], voice: np.ndarray) -> list[dict]:
    """Tokenise every sentence once, outside every timed path."""
    prepared = []
    for entry in texts:
        if not entry.get("sentences"):
            raise SystemExit("inference/texts.json has no phonemes; run inference.g2p first.")
        feeds, ids_per_sentence, dropped = [], [], 0
        for sentence in entry["sentences"]:
            ids, n_dropped = metrics.tokenize(sentence["phonemes"], vocab)
            dropped += n_dropped
            ids_per_sentence.append(ids)
            feeds.append(
                {
                    "input_ids": np.asarray([ids], dtype=np.int64),
                    "style": voice[len(ids) - 2],  # row = token count without padding, [1, 256]
                    "speed": np.asarray([1.0], dtype=np.float32),
                }
            )
        prepared.append(
            {
                "id": entry["id"],
                "feeds": feeds,
                "tokens_sha256": model.token_ids_sha256(ids_per_sentence),
                "dropped_chars": dropped,
            }
        )
    return prepared


def create_session(provider: str, model_path: Path, trt_cache: Path, verbose: bool = False):
    import onnxruntime as ort

    if provider in split.ENVIRONMENT:
        return create_split_session(provider, verbose)
    return ort.InferenceSession(
        str(model_path),
        sess_options=model.session_options(verbose),
        providers=model.provider_list(provider, trt_cache),
    )


def create_split_session(provider: str, verbose: bool = False) -> split.SplitSession:
    """One TensorRT-only session per piece written by split.write_pieces (SPEC 9, 2026-12-07)."""
    import onnxruntime as ort

    providers = split.provider_lists(split.cache_dir(model.ROOT, provider))
    sessions = {}
    for piece, _, _ in split.PIECES:
        opts = model.session_options(verbose)
        for key, value in split.session_config().items():
            opts.add_session_config_entry(key, value)
        path = split.piece_dir(model.ROOT, provider) / f"{piece}.onnx"
        sessions[piece] = ort.InferenceSession(
            str(path), sess_options=opts, providers=providers[piece]
        )
    return split.SplitSession(sessions)


def providers_per_session(session) -> dict[str, list[str]]:
    """The providers of every ONNX Runtime session behind `session`: one per piece for
    `trt-split`, else the one session. The provider check runs on each (SPEC 9, 2026-12-07)."""
    if isinstance(session, split.SplitSession):
        return session.providers_by_piece()
    return {"model": session.get_providers()}


@contextlib.contextmanager
def captured_stderr():
    """Collect what native code (ONNX Runtime, TensorRT) writes to file descriptor 2."""
    holder: dict[str, str] = {}
    with tempfile.TemporaryFile(mode="w+b") as log:
        saved = os.dup(2)
        os.dup2(log.fileno(), 2)
        try:
            yield holder
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            log.seek(0)
            holder["text"] = log.read().decode(errors="replace")


def node_placement(provider: str, model_path: Path, trt_cache: Path) -> dict[str, int]:
    """Create a second, verbose session and read where ONNX Runtime put the nodes."""
    with captured_stderr() as log:
        create_session(provider, model_path, trt_cache, verbose=True)
    return metrics.parse_node_placement(log["text"])


def error_lines(log: str, limit: int = 6) -> list[str]:
    """The first few ERROR lines of a native log, without timestamps and colour codes."""
    clean = re.sub(r"\x1b\[[0-9;]*m", "", log)
    found = [line.split("] ", 1)[-1][:300] for line in clean.splitlines() if " ERROR]" in line]
    return found[:limit]


def run_text(session, feeds: list[dict]) -> tuple[float, float, list[np.ndarray]]:
    """One text: (time to first audio in s, wall time in s, waveform per sentence)."""
    waves = []
    start = time.perf_counter()
    first = 0.0
    for i, feed in enumerate(feeds):
        waves.append(np.asarray(session.run(None, feed)[0]).reshape(-1))
        if i == 0:
            first = time.perf_counter() - start
    return first, time.perf_counter() - start, waves


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(metrics.SAMPLE_RATE)
        f.writeframes(pcm.tobytes())


def summarize_rows(prepared: list[dict], per_text: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for item in prepared:
        runs = per_text[item["id"]]
        row = {
            "text": item["id"],
            "sentences": len(item["feeds"]),
            "tokens_sha256": item["tokens_sha256"],
            "dropped_chars": item["dropped_chars"],
        }
        for field in ("ttfa_ms", "wall_s", "audio_s", "rtf", "audio_s_per_s", "usd_per_audio_hour"):
            s = metrics.summarize([r[field] for r in runs])
            row[field], row[f"{field}_min"], row[f"{field}_max"] = s["median"], s["min"], s["max"]
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--provider", required=True, choices=model.PROVIDERS)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--runs", type=int, default=10)
    args = ap.parse_args(argv)

    model.verify_files()
    model_path = model.MODEL_DIR / "onnx" / "model.onnx"
    trt_cache = model.ROOT / "models" / "trt-cache"
    prepared = prepare(model.load_texts(), model.load_vocab(), model.load_voice())
    command = "python -m inference.run " + " ".join(argv if argv is not None else sys.argv[1:])
    meta = {
        "command": command,
        "git": os.environ.get("CK_GIT", "[X]"),
        "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **{k: v for k, v in model.host_meta().items() if k != "clocks"},
        "clocks_before": model.gpu_clocks(),
    }
    result: dict = {"meta": meta, "provider": args.provider}

    import onnxruntime as ort

    result["ort_version"] = ort.__version__
    if args.provider in split.ENVIRONMENT:
        # Before any session: TensorRT reads the environment when it builds an engine.
        os.environ.update(split.ENVIRONMENT[args.provider])
        result["environment"] = split.ENVIRONMENT[args.provider]
        reduce_sine = args.provider in split.SINE_REDUCED
        result["sine_argument_reduced"] = reduce_sine
        paths = split.write_pieces(
            model_path, split.piece_dir(model.ROOT, args.provider), reduce_sine=reduce_sine
        )
        result["pieces"] = {piece: {"sha256": model.sha256_file(p)} for piece, p in paths.items()}
    failure: Exception | None = None
    with captured_stderr() as native:
        try:
            t0 = time.perf_counter()
            session = create_session(args.provider, model_path, trt_cache)
            session_s = time.perf_counter() - t0
            # Without this, session.run() swallows a failing provider, switches to CUDA/CPU and
            # retries once; the numbers would then belong to another provider.
            session.disable_fallback()
            used = session.get_providers()
            wanted = model.FIRST_PROVIDER[args.provider]
            assigned = providers_per_session(session)
            for name, providers in assigned.items():
                if not providers or providers[0] != wanted:
                    raise RuntimeError(
                        f"providers assigned to {name}: {providers}, first one is not {wanted}"
                    )
            names = {i.name for i in session.get_inputs()}
            if names != EXPECTED_INPUTS:
                raise SystemExit(
                    f"graph inputs are {sorted(names)}; update EXPECTED_INPUTS and DATA.md"
                )

            t0 = time.perf_counter()
            session.run(None, prepared[0]["feeds"][0])
            first_call_s = time.perf_counter() - t0
            for _ in range(args.warmup):
                for item in prepared:
                    run_text(session, item["feeds"])

            per_text: dict[str, list[dict]] = {item["id"]: [] for item in prepared}
            model.OUT_DIR.mkdir(parents=True, exist_ok=True)
            for k in range(args.runs):
                for item in prepared:
                    first, wall, waves = run_text(session, item["feeds"])
                    samples = np.concatenate(waves)
                    audio_s = len(samples) / metrics.SAMPLE_RATE
                    per_s = metrics.audio_seconds_per_second(wall, audio_s)
                    per_text[item["id"]].append(
                        {
                            "ttfa_ms": first * 1000,
                            "wall_s": wall,
                            "audio_s": audio_s,
                            "rtf": metrics.real_time_factor(wall, audio_s),
                            "audio_s_per_s": per_s,
                            "usd_per_audio_hour": metrics.usd_per_audio_hour(per_s),
                        }
                    )
                    if k < KEPT_PASSES:
                        stem = model.OUT_DIR / f"{args.provider}-{item['id']}-r{k}"
                        np.save(f"{stem}.npy", samples.astype(np.float32))
                        if k == 0:
                            write_wav(Path(f"{stem}.wav"), samples)
            if providers_per_session(session) != assigned:
                changed = providers_per_session(session)
                raise RuntimeError(f"providers changed during the run: {assigned} -> {changed}")
            if args.provider in split.ENVIRONMENT:
                for piece, names in session.providers_by_piece().items():
                    result["pieces"][piece]["providers_used"] = names
            result.update(
                status="ok",
                providers_used=used,
                cold_start={"session_s": session_s, "first_call_s": first_call_s},
                node_placement=node_placement(args.provider, model_path, trt_cache),
                warmup_passes=args.warmup,
                timed_passes=args.runs,
                rows=summarize_rows(prepared, per_text),
            )
        except SystemExit:
            raise
        except Exception as err:  # a provider that cannot run is a result, not a crash
            failure = err
    if failure is not None:
        errors = error_lines(native["text"])
        if not args.provider.startswith("trt"):
            print(native["text"][-2000:], file=sys.stderr)
            raise failure
        reason = f"{type(failure).__name__}: {failure}"[:1500]
        result.update(status="not completed", reason=reason, native_errors=errors, rows=[])
    meta["clocks_after"] = model.gpu_clocks()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}: status {result['status']}")
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
