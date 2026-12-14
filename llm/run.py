"""SPEC 16: Q1, Q2 and Q3 against a running server; writes the results files of results/nemotron/.

    python -m llm.run q1 --engine vllm --checkpoint nemotron-bf16 --clocks locked --out FILE
    python -m llm.run q2 --checkpoint nemotron-bf16 --out FILE
    python -m llm.run q3 --model nemotron-bf16 --length 16384 --log SERVER.log --out FILE [--real]

Run in the engine's environment (the tokenizer comes from transformers), from the repository
root, with the server already up (llm/session.sh starts it and passes its command line in
CK_SERVER_COMMAND). The model directories are models/llm/<directory> (DATA.md).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from llm import capacity, client, gsm8k, metrics, prompts

HOST, PORT = "127.0.0.1", 8000
MODELS_DIR = Path("models/llm")
# name: (directory, Hugging Face repository, revision, precision); DATA.md, SPEC 16
MODELS = {
    "nemotron-bf16": (
        "nemotron-nano-9b-v2",
        "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        "6533e8de2c68e4536bf7c411d7a3ce5734111476",
        "bf16",
    ),
    "nemotron-fp8": (
        "nemotron-nano-9b-v2-fp8",
        "nvidia/NVIDIA-Nemotron-Nano-9B-v2-FP8",
        "8bc5eece2eb5514c4bca7f2ec655b91eb554f4c0",
        "fp8",
    ),
    "qwen3-8b": ("qwen3-8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "bf16"),
}
GSM8K_FILE = MODELS_DIR / "gsm8k" / "test.jsonl"
PROMPT_TOKENS, OUTPUT_TOKENS = 1024, 256  # Q1 and Q3's prompt
LEVELS = (1, 8, 32)
Q2_MAX_TOKENS, Q2_IN_FLIGHT = 2048, 64
Q3_TAIL = 16  # Q3: prompts of P + L - 16 tokens, 16 output tokens
CLOCK_QUERY = (
    "nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader"
)
CLOCK_EVENT_QUERY = (
    "nvidia-smi --query-gpu=clocks_event_reasons_counters.sw_power_cap,"
    "clocks_event_reasons_counters.sw_thermal_slowdown,"
    "clocks_event_reasons_counters.hw_thermal_slowdown,"
    "clocks_event_reasons_counters.hw_power_brake_slowdown --format=csv,noheader"
)


def shell(command: str) -> str:
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout.strip()


def requests_for_level(c: int) -> int:
    return max(8, 4 * c)  # SPEC 16: 8, 32, 128


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def base_meta(name: str) -> dict:
    directory, repo, revision, precision = MODELS[name]
    return {
        "command": " ".join(sys.argv),
        "git": os.environ.get("CK_GIT", "unknown"),
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": shell("nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1"),
        "driver": shell("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1"),
        "vllm": _version("vllm"),
        "tensorrt_llm": _version("tensorrt_llm"),
        "torch": _version("torch"),
        "transformers": _version("transformers"),
        "model": name,
        "repository": repo,
        "revision": revision,
        "precision": precision,
        "directory": str(MODELS_DIR / directory),
        "server_command": os.environ.get("CK_SERVER_COMMAND", "unknown"),
        # the server's engine and version, read in the server's environment (llm/session.sh); the
        # versions above are the client's, which runs in vLLM's environment for both engines
        "engine_version": os.environ.get("CK_ENGINE_VERSION", "unknown"),
        "clocks_before": shell(CLOCK_QUERY),
        "clock_events_before": shell(CLOCK_EVENT_QUERY),
    }


def finish_meta(meta: dict) -> dict:
    meta["clocks_after"] = shell(CLOCK_QUERY)
    meta["clock_events_after"] = shell(CLOCK_EVENT_QUERY)
    return meta


def tokenizer_of(name: str):
    from transformers import AutoTokenizer  # the engine's environment

    tok = AutoTokenizer.from_pretrained(MODELS_DIR / MODELS[name][0])
    return lambda text: tok(text, add_special_tokens=False)["input_ids"]


def questions() -> list[str]:
    return [item["question"] for item in gsm8k.load_items(GSM8K_FILE.read_text())]


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {path}")


def _completion_body(name: str, ids: list[int], max_tokens: int, stream: bool) -> dict:
    body = {
        "model": name,
        "prompt": ids,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body


def cmd_q1(args) -> int:
    meta = base_meta(args.checkpoint) | {"engine": args.engine, "clocks": args.clocks}
    meta |= {"prompt_tokens": PROMPT_TOKENS, "output_tokens": OUTPUT_TOKENS}
    needed = sum(c + requests_for_level(c) for c in LEVELS)
    ids = prompts.token_prompts(tokenizer_of(args.checkpoint), questions(), needed, PROMPT_TOKENS)
    nxt = 0
    rows, requests = [], []
    t_run = time.perf_counter()
    for c in LEVELS:
        warm, nxt = ids[nxt : nxt + c], nxt + c
        n = requests_for_level(c)
        timed_ids, first_index, nxt = ids[nxt : nxt + n], nxt, nxt + n

        def job(p):
            body = _completion_body(args.checkpoint, p, OUTPUT_TOKENS, True)
            return lambda: client.stream_completion(HOST, PORT, body)

        client.closed_loop([job(p) for p in warm], c)  # warm-up, not recorded
        sampler = client.MetricsSampler(HOST, PORT, 0.5) if args.engine == "vllm" else None
        if sampler:
            sampler.__enter__()
        try:
            records = client.closed_loop([job(p) for p in timed_ids], c)
        finally:
            if sampler:
                sampler.__exit__()
        t_begin = min(r["t0"] for r in records)
        t_end = max(r["t_done"] for r in records)
        row = metrics.level_row(
            records, concurrency=c, expected_tokens=OUTPUT_TOKENS, t_begin=t_begin, t_end=t_end
        )
        counts = metrics.max_running_waiting(sampler.samples if sampler else [])
        row = (
            {
                "engine": args.engine,
                "checkpoint": args.checkpoint,
                "precision": MODELS[args.checkpoint][3],
                "clocks": args.clocks,
                "prompt_tokens": PROMPT_TOKENS,
                "output_tokens": OUTPUT_TOKENS,
            }
            | row
            | counts
        )
        rows.append(row)
        for k, r in enumerate(records):
            rel = {
                key: (None if r[key] is None else round(r[key] - t_run, 6))
                for key in ("t0", "t1", "t2", "t_done")
            }
            requests.append(r | rel | {"concurrency": c, "prompt_index": first_index + k})
        print(
            json.dumps(
                {k: row[k] for k in ("concurrency", "ttft_ms_median", "output_tok_s", "checked")}
            )
        )
    write(args.out, {"meta": finish_meta(meta), "rows": rows, "requests": requests})
    return 0 if all(row["checked"] for row in rows) else 3


def cmd_q2(args) -> int:
    meta = base_meta(args.checkpoint) | {"engine": "vllm", "clocks": "stock"}
    meta |= {"max_tokens": Q2_MAX_TOKENS, "in_flight": Q2_IN_FLIGHT, "dataset": str(GSM8K_FILE)}
    items = gsm8k.load_items(GSM8K_FILE.read_text())

    def job(item):
        body = {
            "model": args.checkpoint,
            "messages": gsm8k.messages(item["question"]),
            "temperature": 0,
            "max_tokens": Q2_MAX_TOKENS,
            "seed": 0,
            "n": 1,
        }

        def run():
            status, data = client.post_json(HOST, PORT, "/v1/chat/completions", body)
            if status != 200 or not isinstance(data, dict):
                return {"status": status, "response": "", "finish_reason": None, "tokens": None}
            choice = data["choices"][0]
            return {
                "status": status,
                "response": choice["message"].get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "tokens": (data.get("usage") or {}).get("completion_tokens"),
            }

        return run

    t0 = time.perf_counter()
    answers = client.closed_loop([job(item) for item in items], Q2_IN_FLIGHT)
    meta["wall_s"] = round(time.perf_counter() - t0, 3)
    rows = []
    for item, ans in zip(items, answers, strict=True):
        scored = gsm8k.score(item["reference"], ans["response"])
        rows.append(
            {
                "index": item["index"],
                "reference": item["reference"],
                "prediction": scored["prediction"],
                "correct": scored["correct"],
                "finish_reason": ans["finish_reason"],
                "completion_tokens": ans["tokens"],
                "status": ans["status"],
                "response": ans["response"],
            }
        )
    summary = gsm8k.summarize(rows)
    failed = sum(1 for row in rows if row["status"] != 200)
    data = {"meta": finish_meta(meta), **summary, "failed_requests": failed, "rows": rows}
    write(args.out, data)
    print(json.dumps(summary | {"failed_requests": failed}))
    return 0 if failed == 0 else 3


def _q3_check(name: str, ids: list[list[int]]) -> dict:
    """Send len(ids) requests together; sample /metrics every 0.25 s around them."""
    sampler = client.MetricsSampler(HOST, PORT, 0.25)
    before = sampler.read()["preemptions"]

    def job(p):
        body = _completion_body(name, p, Q3_TAIL, False)
        return lambda: client.post_json(HOST, PORT, "/v1/completions", body)

    with sampler:
        answers = client.closed_loop([job(p) for p in ids], len(ids))
    after = sampler.read()["preemptions"]
    if before is None or after is None:
        raise SystemExit("vllm:num_preemptions not found in /metrics: Q3's check cannot run")
    tokens = [
        (data.get("usage") or {}).get("completion_tokens") if isinstance(data, dict) else None
        for _, data in answers
    ]
    ok = all(status == 200 for status, _ in answers) and all(t == Q3_TAIL for t in tokens)
    return {
        "requests": len(ids),
        "samples": sampler.samples,
        "preemptions_before": before,
        "preemptions_after": after,
        "statuses": [status for status, _ in answers],
        "completion_tokens": tokens,
        "outputs_ok": ok,
    }


def cmd_q3(args) -> int:
    name = args.model
    meta = base_meta(name) | {
        "engine": "vllm",
        "clocks": "stock",
        "weights": "real" if args.real else "dummy",
    }
    config = json.loads((MODELS_DIR / MODELS[name][0] / "config.json").read_text())
    log = capacity.parse_vllm_log(args.log.read_text())
    tokens = PROMPT_TOKENS + args.length
    c = capacity.capacity(log["max_concurrency"])
    data = {
        "meta": meta,
        "model": name,
        "prompt_tokens": PROMPT_TOKENS,
        "output_tokens": args.length,
        "config": config,
        "log": log,
        "capacity": c,
        "bytes_per_request_config": capacity.bytes_per_request(config, tokens),
        "bytes_per_request_vllm": log["kv_cache_gib"] * 2**30 / log["max_concurrency"]
        if log["max_concurrency"] > 0
        else None,
        "gpu_memory_used_mib": shell(
            "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"
        ),
        "verified": False,
    }
    if c >= 1:
        ids = prompts.token_prompts(tokenizer_of(name), questions(), 2 * c + 1, tokens - Q3_TAIL)
        fits = _q3_check(name, ids[:c])
        f = capacity.fits_verdict(
            c,
            fits["samples"],
            fits["preemptions_before"],
            fits["preemptions_after"],
            fits["outputs_ok"],
        )
        limit = _q3_check(name, ids[c:])
        lim = capacity.limit_verdict(
            c, limit["samples"], limit["preemptions_before"], limit["preemptions_after"]
        )
        data["check_c"] = fits | f
        data["check_c_plus_1"] = limit | lim
        data["verified"] = f["passed"] and lim["shown"]
    if args.real:
        dummy = json.loads(args.dummy.read_text())
        data["control"] = capacity.control_verdict(
            {"kv_cache_gib": dummy["log"]["kv_cache_gib"], "capacity": dummy["capacity"]},
            {"kv_cache_gib": log["kv_cache_gib"], "capacity": c},
        ) | {"dummy_file": args.dummy.name}
    finish_meta(meta)
    write(args.out, data)
    print(
        json.dumps(
            {k: data[k] for k in ("capacity", "verified", "bytes_per_request_config")}
            | {"log": log}
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q1 = sub.add_parser("q1")
    q1.add_argument("--engine", choices=["vllm", "trtllm"], required=True)
    q1.add_argument("--checkpoint", choices=["nemotron-bf16", "nemotron-fp8"], required=True)
    q1.add_argument("--clocks", choices=["locked", "stock"], required=True)
    q1.add_argument("--out", type=Path, required=True)
    q2 = sub.add_parser("q2")
    q2.add_argument("--checkpoint", choices=["nemotron-bf16", "nemotron-fp8"], required=True)
    q2.add_argument("--out", type=Path, required=True)
    q3 = sub.add_parser("q3")
    q3.add_argument("--model", choices=["nemotron-bf16", "qwen3-8b"], required=True)
    q3.add_argument("--length", type=int, required=True)
    q3.add_argument("--log", type=Path, required=True)
    q3.add_argument("--out", type=Path, required=True)
    q3.add_argument("--real", action="store_true", help="the control: real weights")
    q3.add_argument("--dummy", type=Path, help="with --real: the dummy run at the same length")
    args = ap.parse_args(argv)
    if args.cmd == "q3" and args.real and args.dummy is None:
        ap.error("--real needs --dummy")
    return {"q1": cmd_q1, "q2": cmd_q2, "q3": cmd_q3}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
