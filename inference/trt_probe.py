"""Build Kokoro's graph, prefixes of it and its three pieces with TensorRT directly, not through
ONNX Runtime (SPEC 9, amendment of 2026-12-07). No timing of the model and no audio.

    # one build, in this process (the driver below starts one process per build)
    python -m inference.trt_probe build ONNX --log LOG [--prefix N | --piece NAME]
    # the whole record: the whole graph, two bisections over prefixes, the three pieces
    LD_LIBRARY_PATH=... flock /tmp/gpu-timing.lock uv run --group inference --group trt \
        python -m inference.trt_probe all --out results/locked/trt-kokoro-probe.json

A prefix of n nodes keeps the first n nodes of the graph (exported in topological order) and makes
every tensor they hand to a later node an output (`split.frontier`). The whole graph and its
prefixes are built with one profile, `input_ids` of 65 ids (the first sentence of `short`); a
piece with the profiles of `split.PROFILES`. TensorRT's verbose log of every build is kept in
`models/trt-probe/logs/` (git-ignored); the record keeps the error lines.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from inference import split

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "models" / "trt-probe"
FIRST_SENTENCE_IDS = 65  # tokens of the first sentence of `short`, padding included
MYELIN = "Myelin graph could not be created"


def first_failure(lo: int, hi: int, fails) -> tuple[int, int]:
    """Bisection: (last n that passes, first n that fails), given that lo passes and hi fails.

    `fails(n)` is called only strictly between lo and hi.
    """
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fails(mid):
            hi = mid
        else:
            lo = mid
    return lo, hi


def prefix_model(model, n: int):
    """The first n nodes as a model, with the frontier tensors as its outputs."""
    import onnx

    g = model.graph
    nodes = list(g.node[:n])
    outputs = split.frontier(g.node, n, [o.name for o in g.output])
    known = {v.name: v for v in [*g.value_info, *g.output]}
    missing = [t for t in outputs if t not in known]
    if missing:
        raise SystemExit(f"no type for {missing[:3]}: the graph's value_info is incomplete")
    used = {name for node in nodes for name in node.input if name}
    graph = onnx.helper.make_graph(
        nodes,
        f"prefix_{n}",
        [v for v in g.input if v.name in used],
        [known[t] for t in outputs],
        [t for t in g.initializer if t.name in used],
    )
    opsets = model.opset_import
    return onnx.helper.make_model(graph, opset_imports=opsets, ir_version=model.ir_version)


def build(args) -> int:
    """One build with TensorRT's verbose log; prints a JSON line and exits 0 if it built."""
    import onnx
    import tensorrt_bindings as trt

    class FileLogger(trt.ILogger):
        def __init__(self, path: Path):
            trt.ILogger.__init__(self)
            self.file = path.open("w", buffering=1)
            self.errors: list[str] = []
            self.myelin = False

        def log(self, severity, msg):
            self.file.write(f"[{severity.name}] {msg}\n")
            if MYELIN in msg:
                self.myelin = True
            if severity in (trt.ILogger.Severity.ERROR, trt.ILogger.Severity.INTERNAL_ERROR):
                self.errors.append(msg[:400])

    model = onnx.load(args.onnx)
    record: dict = {"onnx": str(args.onnx), "tensorrt": trt.__version__}
    if args.prefix:
        model = prefix_model(model, args.prefix)
        last = model.graph.node[-1]
        record.update(prefix=args.prefix, last_node=last.name, last_op=last.op_type)
        record["outputs"] = len(model.graph.output)
    record["nodes"] = len(model.graph.node)
    profile = (
        split.PROFILES[args.piece] if args.piece else {"input_ids": [(1, FIRST_SENTENCE_IDS)] * 3}
    )
    args.log.parent.mkdir(parents=True, exist_ok=True)
    logger = FileLogger(args.log)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    parsed = parser.parse(model.SerializeToString())
    record.update(
        parsed=bool(parsed),
        parser_errors=[str(parser.get_error(i))[:400] for i in range(parser.num_errors)][:5],
        network_layers=network.num_layers,
    )
    plan = None
    if parsed:
        config = builder.create_builder_config()
        shapes = builder.create_optimization_profile()
        for name, (low, opt, high) in profile.items():
            shapes.set_shape(name, low, opt, high)
        config.add_optimization_profile(shapes)
        t0 = time.perf_counter()
        plan = builder.build_serialized_network(network, config)
        record["build_s"] = round(time.perf_counter() - t0, 1)
    record.update(built=plan is not None, myelin_warning=logger.myelin, errors=logger.errors[:3])
    print(json.dumps(record), flush=True)
    return 0 if plan is not None else 1


def _build_in_child(onnx_path: Path, log: Path, *extra: str) -> dict:
    cmd = [sys.executable, "-m", "inference.trt_probe", "build", str(onnx_path), "--log", str(log)]
    done = subprocess.run([*cmd, *extra], cwd=ROOT, capture_output=True, text=True)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        raise RuntimeError(f"build process gave no record: {done.stderr[-1500:]}")
    record = json.loads(lines[-1])
    print(json.dumps(record), flush=True)
    return record


def run_all(args) -> int:
    import onnx

    from inference import model as kokoro

    kokoro.verify_files()
    whole = kokoro.MODEL_DIR / "onnx" / "model.onnx"
    graph = onnx.load(str(whole), load_external_data=False).graph
    n_nodes = len(graph.node)
    logs = WORK / "logs"
    meta = {
        "command": "python -m inference.trt_probe " + " ".join(sys.argv[1:]),
        "git": os.environ.get("CK_GIT", "[X]"),
        "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **{k: v for k, v in kokoro.host_meta().items() if k != "clocks"},
        "onnx": onnx.__version__,
        "clocks_before": kokoro.gpu_clocks(),
    }
    result: dict = {"meta": meta, "graph_nodes": n_nodes}
    result["whole"] = _build_in_child(whole, logs / "whole.log")

    def node_info(n: int) -> dict:
        node = graph.node[n - 1]  # the last node of the prefix of n nodes
        return {"prefix": n, "last_node": node.name, "last_op": node.op_type}

    def bisect(name: str, fails) -> dict:
        tried = []

        def probe(n: int) -> bool:
            record = _build_in_child(whole, logs / f"{name}-{n}.log", "--prefix", str(n))
            tried.append(record)
            return fails(record)

        last_ok, first_fail = first_failure(1, n_nodes, probe)
        return {"last_ok": node_info(last_ok), "first_fail": node_info(first_fail), "builds": tried}

    # Any failure, then the warning of the whole graph's failure.
    result["bisect_any_failure"] = bisect("any", lambda r: not r["built"])
    result["bisect_myelin_warning"] = bisect("myelin", lambda r: r["myelin_warning"])

    paths = split.write_pieces(whole, WORK / "pieces")
    result["pieces"] = {}
    for piece, path in paths.items():
        record = _build_in_child(path, logs / f"piece-{piece}.log", "--piece", piece)
        record["sha256"] = kokoro.sha256_file(path)
        record["profile"] = {k: [list(s) for s in v] for k, v in split.PROFILES[piece].items()}
        result["pieces"][piece] = record
    meta["clocks_after"] = kokoro.gpu_clocks()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    one = sub.add_parser("build")
    one.add_argument("onnx", type=Path)
    one.add_argument("--log", required=True, type=Path)
    one.add_argument("--prefix", type=int, default=0)
    one.add_argument("--piece", choices=[p for p, _, _ in split.PIECES])
    every = sub.add_parser("all")
    every.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    return build(args) if args.mode == "build" else run_all(args)


if __name__ == "__main__":
    sys.exit(main())
