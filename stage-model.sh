#!/bin/sh
set -eu

stage_model() {
    # Use copy-on-write on APFS for large models.
    if [ "$(uname)" = Darwin ] && cp -c "$1" "$TRUNK_STAGING_DIR/$2"; then return; fi
    cp "$1" "$TRUNK_STAGING_DIR/$2"
}

model=${NANO_MODEL:-models/nano-q4_k.gguf}
if [ -f "$model" ]; then
    stage_model "$model" model.gguf
elif [ -n "${NANO_MODEL:-}" ]; then
    echo "Missing NANO_MODEL file: $model" >&2
    exit 1
fi
if [ -f models/nano-q8_0.gguf ]; then
    stage_model models/nano-q8_0.gguf nano-q8_0.gguf
fi
