#!/usr/bin/env bash
# Download the Kokoro-82M ONNX files on the GPU host and record their SHA-256 (docs/DATA.md).
#   REVISION=<commit> inference/fetch_model.sh        (from the repository root)
# Without REVISION the current head of the Hugging Face repository is used and its commit is
# printed, so it can be written into DATA.md. Nothing is committed: models/ is git-ignored.
set -euo pipefail
repo=onnx-community/Kokoro-82M-v1.0-ONNX
files=(onnx/model.onnx voices/af_heart.bin tokenizer.json config.json)
dest=models/kokoro
mkdir -p "$dest"
if [ -z "${REVISION:-}" ]; then
  REVISION=$(uv run --group inference python -c \
    "from huggingface_hub import HfApi; print(HfApi().model_info('$repo').sha)")
fi
echo "revision $REVISION"
uv run --group inference hf download "$repo" "${files[@]}" \
  --revision "$REVISION" --local-dir "$dest"
(cd "$dest" && sha256sum "${files[@]}") > "$dest/SHA256SUMS"
echo "$REVISION" > "$dest/REVISION"
ls -l "$dest/onnx/model.onnx" "$dest/voices/af_heart.bin" "$dest/tokenizer.json" "$dest/config.json"
cat "$dest/SHA256SUMS"
