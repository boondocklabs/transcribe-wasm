#!/bin/sh
set -eu

stage_model() {
    # Use copy-on-write on APFS for large models.
    dest="$TRUNK_STAGING_DIR/$2"
    if [ "$(uname)" != Darwin ] || ! cp -c "$1" "$dest"; then
        cp "$1" "$dest"
    fi
    # Embed the version in the page so a cache hit needs no network check.
    digest=$(shasum -a 256 "$dest")
    bytes=$(wc -c < "$dest" | tr -d ' ')
    html="$TRUNK_STAGING_DIR/index.html"
    sed "s/id=\"loader\"/id=\"loader\" data-$3=\"${digest%% *}:$bytes\"/" "$html" > "$html.tmp"
    mv "$html.tmp" "$html"
}

model=${NANO_MODEL:-models/nano-dual-timed-q4_k.gguf}
if [ -z "${NANO_MODEL:-}" ] && [ ! -f "$model" ]; then
    model=models/nano-q4_k.gguf
fi
if [ -f "$model" ]; then
    stage_model "$model" model.gguf q4
elif [ -n "${NANO_MODEL:-}" ]; then
    echo "Missing NANO_MODEL file: $model" >&2
    exit 1
fi
if [ -f models/nano-q8_0.gguf ]; then
    stage_model models/nano-q8_0.gguf nano-q8_0.gguf q8
fi
