# Paired online CTC evaluation

Run from the transcribe-wasm checkout on a machine with the unified Rust corpus available. Use the dual Q4_K checkpoint, with its original teacher and separate tuned 12-block prefix.

```sh
trunk build
mkdir -p target/eval
cp dist/transcribe-wasm.js dist/transcribe-wasm_bg.wasm bench/online.{html,js} target/eval/
cp models/nano-dual-timed-q4_k.gguf target/eval/model.gguf
node bench/stage.mjs /data/training/Transcribe/v1 target/eval 4446
```

Serve only target/eval on localhost with the WASM MIME type enabled. Open online.html in a single WebGPU tab. After completion, save the metrics and run `node bench/summary.mjs /path/to/scores.jsonl`.

## Protocol

Each fresh run starts with zero adapter output. Select 100 unique test-clean clips up to 12.8 seconds, using a Fisher-Yates shuffle seeded by the speaker ID. Each side gets identical 16 kHz mono samples, 320 ms chunks and a preview correction every four full chunks before the end. The last partial chunk is included. This uses corpus endpoints, bypassing microphone VAD. The model uses English verbatim mode.

At each endpoint, verify both proposals with the original Nano encoder and decoder. Alternate evaluation order. Count accepted candidates as a fraction of all final tokens, including tokens generated after greedy fallback. Train only after both outputs are measured, using the original decoder IDs from the frozen arm. Adapter state carries forward. Neither stream retains its acoustic history across utterances. Reference words are used only by the scorer.

WER is total word edit distance divided by total reference words. The scorer lowercases, keeps internal apostrophes, extracts alphanumeric words and leaves digits unexpanded. Raw WER uses the uncorrected CTC path. Preview WER uses the latest revision plus subsequent CTC tokens. Ordered token matches are diagnostic and do not count as speculative acceptance.

Compare paired differences within each 20-clip group. The optional paired bootstrap resamples these observed pairs with fixed predictions. It does not replay different training orders or estimate the variation across speakers.

## Speaker 4446

[Per-utterance counts](results/4446.csv) from one WebGPU run of 100 clips, 444.955 seconds and 1,420 reference words. All 100 updates reached all 12 blocks and the CTC head. Both arms produced identical final token IDs on every clip. The mean update cost was 432 ms. Checkpoint SHA-256 was `889e8e95644433ab637cfa3ce6fc384b3229cdb5dcc29fb21d92ce65efcee681`. PCM SHA-256 was `da2ecdc2c57b8b91a9624963dd3e2c8acaa859455b4cc623c4e1cb94e15aa776`.

| Metric | Frozen | Online |
|---|---:|---:|
| Accepted / final tokens | 964 / 2,058 | 1,003 / 2,058 |
| Decoder passes | 1,099 | 1,091 |
| Raw CTC errors | 160 | 175 |
| Preview errors | 69 | 73 |
| Final errors | 24 | 24 |

The extra 39 accepted tokens saved only eight passes. This measures one speaker in one order and does not demonstrate a throughput or accuracy benefit. The benchmark excludes live segmentation, microphone noise and any time spent recording speech.
