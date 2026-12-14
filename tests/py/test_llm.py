"""TESTING T14.1 to T14.5: the pure parts of llm/ (SPEC 16), on hand-made inputs.

T14.1 GSM8K scoring, T14.2 the Q2 verdict, T14.3 Q1's metrics, T14.4 Q3's cache bytes, log figures
and checks, T14.5 the prompts. Every expected value is worked out here from SPEC 16, not from a run.
Standard library only, so these run in CI.
"""

from __future__ import annotations

import json
import math

import pytest

from llm import capacity, gsm8k, metrics, prompts

# ---------------------------------------------------------------------------------------------
# T14.1: GSM8K scoring


def test_reference_is_the_number_after_the_last_marker():
    answer = (
        "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\n"
        "She makes 9 * 2 = $<<9*2=18>>18 every day at the farmer's market.\n#### 18"
    )
    assert gsm8k.reference_answer(answer) == "18"
    assert gsm8k.reference_answer("so it costs\n#### 1,234") == "1234"
    assert gsm8k.reference_answer("a #### 7 b\n#### -5") == "-5"


def test_last_boxed_matches_nested_braces():
    text = r"first \boxed{3} then \boxed{\frac{3}{4}} done"
    assert gsm8k.last_boxed(text) == r"\frac{3}{4}"
    assert gsm8k.last_boxed("no box here") is None
    assert gsm8k.last_boxed(r"cut off \boxed{12") is None  # no closing brace: not a box


@pytest.mark.parametrize(
    ("response", "prediction"),
    [
        (r"The answer is \boxed{18}.", "18"),
        (r"so \boxed{\frac{3}{4}}", "4"),  # the last number inside the box
        ("We get 5 apples and then 7.\nFinal: 12 apples", "12"),  # no box: whole response
        ("Total is $1,234.50", "1234.50"),
        ("The change is -3 degrees", "-3"),
        (r"\boxed{18} and later 20", "18"),  # the box decides, not the last number overall
        (r"so 7 then \boxed{12", "12"),  # an unclosed box is no box
        ("It costs $18.", "18"),
        ("no numbers here", None),
        (r"value 5 \boxed{x}", None),  # a box without a number: no prediction
    ],
)
def test_prediction_extraction(response, prediction):
    assert gsm8k.extract_prediction(response) == prediction


def test_equality_as_decimal_numbers():
    assert gsm8k.is_correct("18.00", "18")
    assert gsm8k.is_correct("-5", "-5")
    assert gsm8k.is_correct("1234", "1234")
    assert not gsm8k.is_correct("18.5", "18")
    assert not gsm8k.is_correct(None, "18")


def test_score_combines_extraction_and_equality():
    assert gsm8k.score("18", r"... \boxed{18.0}") == {"prediction": "18.0", "correct": True}
    assert gsm8k.score("18", "nothing") == {"prediction": None, "correct": False}


def test_messages_of_spec_16():
    assert gsm8k.messages("What is 2+2?") == [
        {"role": "system", "content": "/no_think"},
        {
            "role": "user",
            "content": "Solve the following math problem. Make sure to put the answer "
            "(and only answer) inside \\boxed{}.\n\nWhat is 2+2?",
        },
    ]


def test_load_items_reads_jsonl_in_order():
    text = (
        json.dumps({"question": "Q one", "answer": "x\n#### 5"})
        + "\n"
        + json.dumps({"question": "Q two", "answer": "y\n#### 1,000"})
        + "\n"
    )
    assert gsm8k.load_items(text) == [
        {"index": 0, "question": "Q one", "reference": "5"},
        {"index": 1, "question": "Q two", "reference": "1000"},
    ]


def test_summary_counts():
    rows = [
        {"correct": True, "finish_reason": "stop", "prediction": "1"},
        {"correct": False, "finish_reason": "length", "prediction": None},
        {"correct": True, "finish_reason": "stop", "prediction": "3"},
        {"correct": False, "finish_reason": "stop", "prediction": "4"},
    ]
    assert gsm8k.summarize(rows) == {
        "items": 4,
        "correct": 2,
        "accuracy_pct": 50.0,
        "finish_length": 1,
        "no_prediction": 1,
    }


# ---------------------------------------------------------------------------------------------
# T14.2: the Q2 verdict


def _rows(correct: list[bool], responses: list[str] | None = None) -> list[dict]:
    responses = responses or [f"r{i}" for i in range(len(correct))]
    return [
        {"index": i, "reference": str(i), "correct": c, "response": r}
        for i, (c, r) in enumerate(zip(correct, responses, strict=True))
    ]


T, F = True, False
BF16_10 = [T, T, T, T, T, T, T, F, F, F]  # 7 right
FP8_10 = [T, T, T, T, T, F, F, T, F, F]  # 6 right: both 0-4, BF16 only 5-6, FP8 only 7


def test_limit_is_26_items():
    assert gsm8k.LIMIT_ITEMS == 26  # 2.0 % of 1319 = 26.38, rounded down (SPEC 16)


def test_paired_counts_and_interval():
    v = gsm8k.compare(_rows(BF16_10), _rows(FP8_10))
    assert (v["items"], v["bf16_correct"], v["fp8_correct"]) == (10, 7, 6)
    assert (v["both"], v["bf16_only"], v["fp8_only"], v["neither"]) == (5, 2, 1, 2)
    assert v["drop_items"] == 1
    assert v["drop_pct"] == pytest.approx(10.0)
    assert v["limit_items"] == 26
    assert v["passed"] is True
    # d = (2 - 1)/10 = 0.1; var = (3 - 1/10)/100 = 0.029; 1.96 * sqrt(0.029) = 0.333776
    lo, hi = v["ci95_pct"]
    assert lo == pytest.approx(-23.3776, abs=1e-3)
    assert hi == pytest.approx(43.3776, abs=1e-3)


@pytest.mark.parametrize(("fp8_wrong", "passed"), [(26, True), (27, False)])
def test_limit_boundary(fp8_wrong, passed):
    bf16 = [True] * 100
    fp8 = [False] * fp8_wrong + [True] * (100 - fp8_wrong)
    v = gsm8k.compare(_rows(bf16), _rows(fp8))
    assert v["drop_items"] == fp8_wrong
    assert v["passed"] is passed


def test_fp8_ahead_passes():
    bf16 = [True] * 50 + [False] * 50
    fp8 = [True] * 60 + [False] * 40
    v = gsm8k.compare(_rows(bf16), _rows(fp8))
    assert v["drop_items"] == -10 and v["passed"] is True


def test_rows_that_do_not_pair_are_an_error():
    a, b = _rows(BF16_10), _rows(FP8_10)
    b[3]["index"] = 99
    with pytest.raises(ValueError):
        gsm8k.compare(a, b)
    b = _rows(FP8_10)
    b[3]["reference"] = "other"
    with pytest.raises(ValueError):
        gsm8k.compare(a, b)
    with pytest.raises(ValueError):
        gsm8k.compare(a, _rows(FP8_10)[:9])


def test_repeat_comparison():
    first = _rows(BF16_10)
    responses = [f"r{i}" for i in range(10)]
    responses[5], responses[7] = "changed", "also changed"
    second = _rows(FP8_10, responses)
    r = gsm8k.compare_repeat(first, second)
    assert (r["items"], r["a_correct"], r["b_correct"]) == (10, 7, 6)
    assert (r["both"], r["a_only"], r["b_only"], r["neither"]) == (5, 2, 1, 2)
    assert r["verdict_changed"] == 3
    assert r["same_response"] == 8


def test_compare_command_writes_the_verdict(tmp_path):
    a, b, out = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "v.json"
    a.write_text(json.dumps({"meta": {}, "rows": _rows(BF16_10)}))
    b.write_text(json.dumps({"meta": {}, "rows": _rows(FP8_10)}))
    assert gsm8k.main(["compare", str(a), str(b), "--out", str(out)]) == 0
    v = json.loads(out.read_text())
    assert v["passed"] is True and v["drop_items"] == 1
    assert gsm8k.main(["compare", str(a), str(b), "--repeat", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["verdict_changed"] == 3


# ---------------------------------------------------------------------------------------------
# T14.3: Q1 metrics


def test_server_sent_events():
    event = metrics.parse_sse_line(b'data: {"choices": [{"text": "a"}]}\n')
    assert event == {"choices": [{"text": "a"}]}
    assert metrics.parse_sse_line("data: [DONE]") == "DONE"
    assert metrics.parse_sse_line(b"\n") is None
    assert metrics.parse_sse_line(b": keep-alive\n") is None
    usage = metrics.parse_sse_line(b'data: {"choices": [], "usage": {"completion_tokens": 256}}')
    assert usage["usage"]["completion_tokens"] == 256


def test_request_record():
    r = metrics.request_record(
        t0=10.0, t1=10.25, t2=15.35, tokens=256, status=200, finish_reason="length"
    )
    assert r["ttft_ms"] == pytest.approx(250.0)
    assert r["decode_tok_s"] == pytest.approx(255 / 5.1)  # 50.0
    assert (r["tokens"], r["status"], r["finish_reason"]) == (256, 200, "length")


def _records(n: int = 8) -> list[dict]:
    order = [3, 0, 7, 5, 1, 6, 2, 4]  # shuffled, so that the summary must sort
    out = []
    for k in order[:n]:
        ttft = 0.1 * (k + 1)  # 100, 200, ..., 800 ms
        decode = 10.0 * (k + 1)  # 10, 20, ..., 80 tokens/s
        t1 = 1.0 + ttft
        out.append(
            metrics.request_record(
                t0=1.0, t1=t1, t2=t1 + 255 / decode, tokens=256, status=200, finish_reason="length"
            )
        )
    return out


def test_level_row():
    row = metrics.level_row(
        _records(), concurrency=1, expected_tokens=256, t_begin=0.0, t_end=20.48
    )
    assert row["concurrency"] == 1 and row["requests"] == 8
    # index rule floor(q*(N-1) + 0.5), N = 8: median index 4, p10 index 1, p90 index 6
    assert row["ttft_ms_median"] == pytest.approx(500.0)
    assert row["ttft_ms_p10"] == pytest.approx(200.0)
    assert row["ttft_ms_p90"] == pytest.approx(700.0)
    assert row["decode_tok_s_median"] == pytest.approx(50.0)
    assert row["output_tok_s"] == pytest.approx(8 * 256 / 20.48)  # 100.0
    assert row["wall_s"] == pytest.approx(20.48)
    assert row["checked"] is True


@pytest.mark.parametrize(
    "change", [{"tokens": 255}, {"finish_reason": "stop"}, {"status": 500, "tokens": 0}]
)
def test_level_check_fails_on_one_bad_request(change):
    records = _records()
    records[2] = records[2] | change
    row = metrics.level_row(records, concurrency=1, expected_tokens=256, t_begin=0.0, t_end=20.0)
    assert row["checked"] is False
    assert metrics.level_check(records, 256) is False
    assert metrics.level_check(_records(), 256) is True


PROMETHEUS = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 7.0
vllm:num_requests_running{engine="1",model_name="m"} 1.0
vllm:num_requests_waiting{engine="0",model_name="m"} 3.0
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{engine="0",model_name="m"} 2.0
vllm:num_preemptions_created{engine="0",model_name="m"} 1.7e9
"""


def test_prometheus_values():
    values = metrics.parse_prometheus(PROMETHEUS)
    assert metrics.metric_value(values, "vllm:num_requests_running") == 8.0  # label sets summed
    assert metrics.metric_value(values, "vllm:num_requests_waiting") == 3.0
    assert metrics.metric_value(values, "vllm:num_preemptions") == 2.0  # read as _total
    assert metrics.metric_value(values, "vllm:num_preemptions_total") == 2.0
    assert metrics.metric_value(values, "vllm:absent") is None


def test_largest_running_and_waiting():
    samples = [
        {"running": 1, "waiting": 7},
        {"running": 8, "waiting": 0},
        {"running": 5, "waiting": 3},
    ]
    assert metrics.max_running_waiting(samples) == {"max_running": 8, "max_waiting": 7}
    assert metrics.max_running_waiting([]) == {"max_running": None, "max_waiting": None}


# ---------------------------------------------------------------------------------------------
# T14.4: Q3 cache bytes, log figures and checks

# The fields of the pinned config.json files that the cache depends on (DATA.md, SPEC 16).
NEMOTRON = {
    "model_type": "nemotron_h",
    "num_hidden_layers": 56,
    "hybrid_override_pattern": "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-",
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_size": 4480,
    "mamba_num_heads": 128,
    "mamba_head_dim": 80,
    "n_groups": 8,
    "ssm_state_size": 128,
    "conv_kernel": 4,
}
QWEN3 = {
    "model_type": "qwen3",
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_size": 4096,
}
TINY = {  # hand-made: 2 Mamba layers, 1 attention, 1 MLP
    "model_type": "nemotron_h",
    "num_hidden_layers": 4,
    "hybrid_override_pattern": "M*-M",
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "hidden_size": 16,
    "mamba_num_heads": 3,
    "mamba_head_dim": 5,
    "n_groups": 1,
    "ssm_state_size": 6,
    "conv_kernel": 4,
}


def test_layer_counts():
    assert capacity.layer_counts(NEMOTRON) == {"mamba": 27, "attention": 4, "mlp": 25}
    assert capacity.layer_counts(QWEN3) == {"mamba": 0, "attention": 36, "mlp": 36}
    assert capacity.layer_counts(TINY) == {"mamba": 2, "attention": 1, "mlp": 1}


def test_bytes_of_the_pinned_configurations():
    assert capacity.attention_bytes_per_token(QWEN3) == 147_456  # 36 * 2 * 8 * 128 * 2
    assert capacity.attention_bytes_per_token(NEMOTRON) == 16_384  # 4 * 2 * 8 * 128 * 2
    # 27 * (3 * 12288 * 2 + 128 * 80 * 128 * 4)
    assert capacity.mamba_bytes_per_request(NEMOTRON) == 143_548_416
    assert capacity.mamba_bytes_per_request(QWEN3) == 0
    assert capacity.bytes_per_request(NEMOTRON, 17_408) == 16_384 * 17_408 + 143_548_416
    assert capacity.bytes_per_request(QWEN3, 17_408) == 2_566_914_048


def test_bytes_of_a_hand_made_configuration():
    # 2 (K and V) * 1 attention layer * 1 key-value head * head size 4 * 2 bytes = 16
    assert capacity.attention_bytes_per_token(TINY) == 16
    # per Mamba layer: conv 3 * (3*5 + 2*1*6) * 2 = 162, SSM 3 * 5 * 6 * 4 = 360
    assert capacity.mamba_bytes_per_request(TINY) == 2 * (162 + 360)
    assert capacity.bytes_per_request(TINY, 10) == 10 * 16 + 1044


VLLM_LOG = "\n".join(
    [
        "(APIServer pid=101) INFO 12-14 04:29:10 [utils.py:300] vLLM 0.35.0",
        "(EngineCore pid=123) INFO 12-14 04:30:01 [model_runner.py:462] "
        "Model loading took 16.57 GiB memory and 35.123456 seconds",
        "(EngineCore pid=123) INFO 12-14 04:30:30 [gpu_worker.py:867] "
        "Available KV cache memory: 2.71 GiB",
        "(EngineCore pid=123) INFO 12-14 04:30:30 [kv_cache_utils.py:1219] "
        "GPU KV cache size: 123,456 tokens, "
        "Maximum concurrency for 17,408 tokens per request: 7.09x",
        "(EngineCore pid=123) INFO 12-14 04:30:30 [extensible_kv_cache.py:546] "
        "Extended KV cache to 120 blocks (2.46 GiB).",
    ]
)


def test_figures_from_the_log():
    # SPEC 16, amendment: the pool is the one committed after warm-up (Extended KV cache to ...);
    # the profiled figure (Available KV cache memory) is kept beside it.
    assert capacity.parse_vllm_log(VLLM_LOG) == {
        "weights_gib": 16.57,
        "kv_cache_profiled_gib": 2.71,
        "kv_cache_blocks": 120,
        "kv_cache_gib": 2.46,
        "kv_cache_tokens": 123_456,
        "max_model_len": 17_408,
        "max_concurrency": 7.09,
    }
    for drop in (
        "Model loading took",
        "Available KV cache memory",
        "Maximum concurrency",
        "Extended KV cache",
    ):
        text = "\n".join(ln for ln in VLLM_LOG.splitlines() if drop not in ln)
        with pytest.raises(ValueError):
            capacity.parse_vllm_log(text)


def test_capacity_is_the_integer_part():
    assert capacity.capacity(7.09) == 7
    assert capacity.capacity(16.0) == 16
    assert capacity.capacity(0.95) == 0


def _samples(*running: int) -> list[dict]:
    return [{"running": r, "waiting": 0} for r in running]


def test_check_of_c():
    ok = capacity.fits_verdict(3, _samples(1, 3, 2), 0, 0, True)
    assert ok["passed"] is True and ok["max_running"] == 3 and ok["preempted"] is False
    assert capacity.fits_verdict(3, _samples(1, 2), 0, 0, True)["passed"] is False
    assert capacity.fits_verdict(3, _samples(3), 0, 1, True)["passed"] is False
    assert capacity.fits_verdict(3, _samples(3), 0, 0, False)["passed"] is False


def test_check_of_c_plus_one():
    shown = capacity.limit_verdict(3, _samples(2, 3, 3), 4, 4)
    assert shown["shown"] is True and shown["max_running"] == 3
    assert capacity.limit_verdict(3, _samples(4), 0, 0)["shown"] is False
    preempted = capacity.limit_verdict(3, _samples(4), 0, 1)
    assert preempted["shown"] is True and preempted["preempted"] is True


def test_control():
    dummy = {"kv_cache_gib": 2.71, "capacity": 7}
    ok = capacity.control_verdict(dummy, {"kv_cache_gib": 2.70, "capacity": 7})
    assert ok["passed"] is True
    assert ok["pool_ratio"] == pytest.approx(2.70 / 2.71)
    assert capacity.control_verdict(dummy, {"kv_cache_gib": 2.68, "capacity": 7})["passed"] is False
    assert capacity.control_verdict(dummy, {"kv_cache_gib": 2.71, "capacity": 6})["passed"] is False


# ---------------------------------------------------------------------------------------------
# T14.5: prompts


def _chars(text: str) -> list[int]:
    return [ord(c) for c in text]


def test_prompts_have_the_length_and_start():
    questions = ["ab", "cd", "ef", "gh"]
    got = prompts.token_prompts(_chars, questions, count=2, length=5, start=1)
    assert got == [_chars("cd\n\ne"), _chars("ef\n\ng")]
    assert all(len(p) == 5 for p in got)


def test_prompts_need_enough_text():
    questions = ["ab", "cd", "ef", "gh"]
    with pytest.raises(ValueError):
        prompts.token_prompts(_chars, questions, count=1, length=100, start=0)
    with pytest.raises(ValueError):
        prompts.token_prompts(_chars, questions, count=5, length=2, start=0)


def test_no_nan_in_hand_made_interval():
    v = gsm8k.compare(_rows([True] * 4), _rows([True] * 4))
    assert v["ci95_pct"] == [0.0, 0.0] and not any(math.isnan(x) for x in v["ci95_pct"])
