#!/usr/bin/env bash
# SPEC 16 / DATA.md: download the pinned model files and GSM8K into $CK_MODELS (default
# ~/work/models, linked as models/llm), anonymously, then check every file against llm/SHA256SUMS.
#   llm/fetch.sh            (GPU host, repository root; needs the project's .venv for `hf`)
set -euo pipefail
models=${CK_MODELS:-$HOME/work/models}
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export HF_HOME=$models/.hf-home
unset HF_TOKEN || true
hf=${CK_HF:-.venv/bin/hf}
mkdir -p "$models/gsm8k"
"$hf" download nvidia/NVIDIA-Nemotron-Nano-9B-v2 --revision 6533e8de2c68e4536bf7c411d7a3ce5734111476 \
  --local-dir "$models/nemotron-nano-9b-v2"
"$hf" download nvidia/NVIDIA-Nemotron-Nano-9B-v2-FP8 --revision 8bc5eece2eb5514c4bca7f2ec655b91eb554f4c0 \
  --local-dir "$models/nemotron-nano-9b-v2-fp8"
# Qwen3-8B: configuration and tokenizer only (SPEC 16: Q3 runs with dummy weights)
"$hf" download Qwen/Qwen3-8B config.json generation_config.json tokenizer.json tokenizer_config.json \
  vocab.json merges.txt model.safetensors.index.json LICENSE README.md \
  --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir "$models/qwen3-8b"
base=https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c
curl -sSfL -o "$models/gsm8k/test.jsonl" "$base/grade_school_math/data/test.jsonl"
curl -sSfL -o "$models/gsm8k/LICENSE" "$base/LICENSE"
(cd "$models" && sha256sum -c --quiet "$OLDPWD/llm/SHA256SUMS") && echo "all files match llm/SHA256SUMS"
[ -e models/llm ] || { mkdir -p models && ln -s "$models" models/llm; }
