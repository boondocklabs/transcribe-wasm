#!/bin/sh
set -eu
model=${NANO_MODEL:-models/nano-q4_k.gguf}
if [ -f "$model" ]; then
    # Use copy-on-write on APFS for the large model.
    dest="$TRUNK_STAGING_DIR/model.gguf"
    if [ "$(uname)" = Darwin ] && cp -c "$model" "$dest"; then exit 0; fi
    cp "$model" "$dest"
elif [ -n "${NANO_MODEL:-}" ]; then
    echo "Missing NANO_MODEL file: $model" >&2
    exit 1
fi
