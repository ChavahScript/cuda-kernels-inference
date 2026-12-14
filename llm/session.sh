#!/usr/bin/env bash
# SPEC 16: one session on the GPU host, under the timing lock for its servers' whole life:
#   CK_GIT=<commit> flock /tmp/gpu-timing.lock llm/session.sh vllm nemotron-bf16   (or nemotron-fp8)
#   CK_GIT=<commit> flock /tmp/gpu-timing.lock llm/session.sh q3
#   CK_GIT=<commit> flock /tmp/gpu-timing.lock llm/session.sh repeat nemotron-bf16
#   CK_GIT=<commit> flock /tmp/gpu-timing.lock llm/session.sh trtllm nemotron-bf16   (or nemotron-fp8)
# vllm: lock the clocks (SPEC 6), start the server, Q1 with a trace, reset the clocks, Q1 at stock
# clocks with a trace, Q2, stop. q3: one server with dummy weights per model and length, its check,
# then the control with real weights. repeat: Q2 of the BF16 checkpoint again. trtllm: Q1 with
# TensorRT-LLM's server (SPEC 16, its box), locked then stock; the client runs in vLLM's
# environment. The clock commands run without their own flock: this script already holds the
# lock (SPEC 16). On any exit the server is stopped and the clocks are reset.
set -euo pipefail
mode=${1:?usage: llm/session.sh vllm CHECKPOINT | q3 | repeat CHECKPOINT | trtllm CHECKPOINT}
out=results/nemotron
mkdir -p "$out/logs"
venv=${CK_VLLM_VENV:-$HOME/work/llm-envs/vllm-0.35.0}
py=$venv/bin/python
export PATH="$venv/bin:/usr/local/cuda-13.5/bin:$PATH"
# No usage statistics leave the host; nothing is fetched from Hugging Face during a run.
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
clock_log=$out/clock-lock.txt
server_pid=""

dir_of() {
  case $1 in
    nemotron-bf16) echo models/llm/nemotron-nano-9b-v2 ;;
    nemotron-fp8) echo models/llm/nemotron-nano-9b-v2-fp8 ;;
    qwen3-8b) echo models/llm/qwen3-8b ;;
    *) echo "unknown model $1" >&2; exit 2 ;;
  esac
}

record_clocks() {  # a line of the clock record: time, what was done, nvidia-smi's reply
  local what=$1 reply=$2
  {
    echo "$(date -u +%FT%TZ) $what"
    [ -n "$reply" ] && echo "  reply: $reply"
    sleep 2
    echo "  clocks: $(nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active --format=csv,noheader)"
  } >> "$clock_log"
}

lock_clocks() {
  record_clocks "sudo -n nvidia-smi -lgc 810,810" "$(sudo -n nvidia-smi -lgc 810,810 2>&1 | tr '\n' ' ')"
  record_clocks "sudo -n nvidia-smi -lmc 6251,6251" "$(sudo -n nvidia-smi -lmc 6251,6251 2>&1 | tr '\n' ' ')"
}

reset_clocks() {
  record_clocks "sudo -n nvidia-smi -rgc" "$(sudo -n nvidia-smi -rgc 2>&1 | tr '\n' ' ')"
  record_clocks "sudo -n nvidia-smi -rmc" "$(sudo -n nvidia-smi -rmc 2>&1 | tr '\n' ' ')"
}

stop_server() {
  if [ -n "$server_pid" ] && kill -0 "$server_pid" 2>/dev/null; then
    kill -INT "$server_pid" 2>/dev/null || true
    for _ in $(seq 60); do kill -0 "$server_pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  server_pid=""
  for _ in $(seq 60); do  # the GPU is free again before the next server or the end
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 1
  done
}

finish() {
  stop_server
  reset_clocks
  record_clocks "end of session ($mode), idle read-back" ""
}
trap finish EXIT

# start_vllm LOGNAME MODEL [extra vllm serve flags...]: the server of SPEC 16; 0 once healthy.
start_vllm() {
  local logname=$1 model=$2
  shift 2
  local cmd=(vllm serve "$(dir_of "$model")" --served-model-name "$model" --dtype bfloat16
    --max-num-seqs 64 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90
    --disable-prefix-caching --generation-config vllm --seed 0 --host 127.0.0.1 --port 8000 "$@")
  export CK_SERVER_COMMAND="${cmd[*]}"
  CK_ENGINE_VERSION="vllm $("$py" -c 'import importlib.metadata as m; print(m.version("vllm"))')"
  export CK_ENGINE_VERSION
  echo "$(date -u +%FT%TZ) ${cmd[*]}" > "$out/logs/$logname.log"
  "${cmd[@]}" >> "$out/logs/$logname.log" 2>&1 &
  server_pid=$!
  for _ in $(seq 900); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "server exited during start-up: $out/logs/$logname.log" >&2
      server_pid=""
      return 1
    fi
    curl -sf http://127.0.0.1:8000/health > /dev/null 2>&1 && return 0
    sleep 1
  done
  echo "server not healthy after 900 s" >&2
  return 1
}

# start_trtllm LOGNAME MODEL: TensorRT-LLM's server with SPEC 16's settings where it has them.
start_trtllm() {
  local logname=$1 model=$2 tvenv=${CK_TRTLLM_VENV:-$HOME/work/llm-envs/trtllm-1.3.0}
  local yaml=$out/logs/$logname.yaml
  printf '%s\n' "kv_cache_config:" "  enable_block_reuse: false" \
    "  free_gpu_memory_fraction: 0.90" "  mamba_ssm_cache_dtype: float32" > "$yaml"
  local cmd=("$tvenv/bin/trtllm-serve" serve "$(dir_of "$model")" --backend pytorch
    --served_model_name "$model" --host 127.0.0.1 --port 8000 --max_batch_size 64 --max_num_tokens 2048 --max_seq_len 4096
    --kv_cache_free_gpu_memory_fraction 0.90 --config "$yaml")
  CK_SERVER_COMMAND="${cmd[*]} (config: $(tr '\n' ' ' < "$yaml"))"
  CK_ENGINE_VERSION="tensorrt_llm $("$tvenv/bin/python" -c 'import importlib.metadata as m; print(m.version("tensorrt_llm"))')"
  export CK_SERVER_COMMAND CK_ENGINE_VERSION
  echo "$(date -u +%FT%TZ) $CK_SERVER_COMMAND" > "$out/logs/$logname.log"
  PATH="$tvenv/bin:$PATH" "${cmd[@]}" >> "$out/logs/$logname.log" 2>&1 &
  server_pid=$!
  for _ in $(seq 1200); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "server exited during start-up: $out/logs/$logname.log" >&2
      server_pid=""
      return 1
    fi
    curl -sf http://127.0.0.1:8000/health > /dev/null 2>&1 && return 0
    sleep 1
  done
  echo "server not healthy after 1200 s" >&2
  return 1
}

nemotron_flags=(--max-model-len 4096 --mamba-ssm-cache-dtype float32)

traced_q1() {  # traced_q1 ENGINE CHECKPOINT CLOCKS
  local name=q1-$1-$2-$3 rc=0
  scripts/gpu_trace.sh "$out/gpu-trace-$name.csv" \
    "$py" -m llm.run q1 --engine "$1" --checkpoint "$2" --clocks "$3" --out "$out/$name.json" || rc=$?
  python3 scripts/gpu_trace.py summary "$out/gpu-trace-$name.csv" --out "$out/gpu-trace-$name.json"
  [ "$rc" -eq 0 ] || echo "$name: exit $rc (a level failed its check; the file says which)" >&2
}

case $mode in
  vllm)
    checkpoint=${2:?checkpoint}
    lock_clocks
    start_vllm "vllm-$checkpoint" "$checkpoint" "${nemotron_flags[@]}"
    traced_q1 vllm "$checkpoint" locked
    reset_clocks
    traced_q1 vllm "$checkpoint" stock
    "$py" -m llm.run q2 --checkpoint "$checkpoint" --out "$out/q2-$checkpoint.json" ||
      echo "q2-$checkpoint: exit $? (failed requests; the file counts them)" >&2
    ;;
  trtllm)
    checkpoint=${2:?checkpoint}
    lock_clocks
    if start_trtllm "trtllm-$checkpoint" "$checkpoint"; then
      traced_q1 trtllm "$checkpoint" locked
      reset_clocks
      traced_q1 trtllm "$checkpoint" stock
    else
      exit 4
    fi
    ;;
  repeat)
    checkpoint=${2:?checkpoint}
    start_vllm "vllm-$checkpoint-repeat" "$checkpoint" "${nemotron_flags[@]}"
    "$py" -m llm.run q2 --checkpoint "$checkpoint" --out "$out/q2-$checkpoint-repeat.json"
    ;;
  q3)
    for model in nemotron-bf16 qwen3-8b; do
      for length in 1024 2048 4096 8192 16384; do
        flags=(--load-format dummy --max-model-len $((1024 + length)))
        [ "$model" = nemotron-bf16 ] && flags+=(--mamba-ssm-cache-dtype float32)
        name=q3-$model-$length
        if start_vllm "$name" "$model" "${flags[@]}"; then
          "$py" -m llm.run q3 --model "$model" --length "$length" --log "$out/logs/$name.log" \
            --out "$out/$name.json" || echo "$name: exit $?" >&2
        fi
        stop_server
      done
    done
    name=q3-nemotron-bf16-real-16384
    if start_vllm "$name" nemotron-bf16 --max-model-len 17408 --mamba-ssm-cache-dtype float32; then
      "$py" -m llm.run q3 --model nemotron-bf16 --length 16384 --log "$out/logs/$name.log" \
        --out "$out/$name.json" --real --dummy "$out/q3-nemotron-bf16-16384.json"
    fi
    ;;
  *)
    echo "unknown mode $mode" >&2
    exit 2
    ;;
esac
