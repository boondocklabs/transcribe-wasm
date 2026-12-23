# Paired online CTC evaluation

Run from the transcribe-wasm checkout on a machine with the unified Rust corpus available. Use the dual Q4_K checkpoint, with its original teacher and separate tuned 12-block prefix.

Enable the optional [online worker feature](../README.md#online-draft-adaptation)
before building. The default inference build excludes the benchmark API.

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

## Independent adaptation variants

Use `online.html?variants` with the same staged inputs. The worker holds a single
dual encoder checkpoint and three independent rank-8 adapters. Their random
factors share the same seed and all output factors start at zero. Every arm
receives the same samples, and final decoding order rotates. The worker scores
all four arms before updating any of them. The frozen arm's final Nano tokens
supply the targets for all three.

| Arm | Encoder rate | CTC head rate | Extra loss |
|---|---:|---:|---|
| Frozen | 0 | 0 | None |
| Quarter rate | 0.0005 | 0.01 | None |
| KL regularized | 0.002 | 0.04 | Framewise KL from the frozen draft |
| Head only | 0 | 0.04 | None |

The original full LoRA comparison uses the single-adapter run at rates
0.002 and 0.04 without regularization. This experiment varies one setting
at a time. The KL term compares the frozen and adapted distributions over
the full CTC vocabulary including blank, at temperature 1. Both CTC and KL
are summed over frames and divided by the number of teacher tokens. The
KL multiplier is 1. The frozen distribution is detached. Head-only tuning
updates only the two LoRA factors at the CTC projection and skips all
encoder checkpointing and backward work.

The JSONL field `pair` is in table order. `updates` contains the three
adaptation reports in the same order without frozen. `loss` is CTC alone
and `penalty` is the weighted KL contribution. Both are measured before
the update. Use `node bench/summary.mjs scores.jsonl variants.csv` to export
per-clip counts. The columns raw, preview and final contain word edit counts,
not percentages. The order of the clips matters for all three trajectories.

### Speaker 4446 variant results

[Per-utterance counts](results/4446-variants.csv). All three runs used one
update per clip. The frozen arm reproduced the original per-clip scores on
all 100 utterances. Every arm produced identical final token IDs, with
24 final word errors across 1,420 reference words (1.69% WER).

| Arm | Accepted / 2,058 | Raw errors | Preview errors | Passes | Mean update |
|---|---:|---:|---:|---:|---:|
| Frozen | 964 | 160 | 69 | 1,099 | — |
| Original full LoRA (previous run) | 1,003 | 175 | 73 | 1,091 | 432 ms |
| Quarter rate | 957 | 165 | 73 | 1,119 | 414 ms |
| KL regularized | 987 | 170 | 71 | 1,088 | 417 ms |
| Head only | 990 | 169 | 72 | 1,102 | 16 ms |

Quarter rate gained one token on each of 13 clips but lost 20 tokens to
an early switch to greedy on clip 85. Head-only tuning improved acceptance
on 26 clips and tied on the rest. It still required three additional
passes in aggregate. None of the adaptations reduced raw or preview WER
on this speaker in this order. Decoder passes exclude training time.

## Head-only minibatches on speaker 4446

Open `online.html?batches` with the same files and run the summary script
on the completed download. The six arms share frozen acoustic features and
reuse verification only for identical proposals on the same audio prefix.
Decoder passes are logical counts per arm. Shared execution precludes
comparing end-to-end wall times here.

Each rank-8 adapter trains only the CTC projection at a fixed learning
rate of 0.04. Each clip contributes its own teacher-token-normalized
gradient. The regularized arms add KL(frozen || adapted) over the full
CTC distribution including blank at weight 1. Average the detached gradients
before clipping and applying SGD. All arms score the clip before training.
Batch 4 makes 25 updates. Batch 8 makes 12 full updates and flushes four
examples after scoring the last clip. In the CSV, applied is the number of
examples in the update (zero while accumulating), and ms measures training
work for that clip.

[Per-utterance results](results/4446-batches.csv). Frozen and batch 1
reproduced every per-clip decoding metric from the previous comparison.
All arms returned identical final IDs on every clip (24 errors, 1.69% WER).

| Head batch | KL | Accepted / 2,058 | Raw errors / 1,420 | Preview errors / 1,420 | Passes |
|---|---|---:|---:|---:|---:|
| Frozen | — | 964 | 160 | 69 | 1,099 |
| 1 | Off | 990 | 169 | 72 | 1,102 |
| 4 | Off | 973 | 162 | 70 | 1,100 |
| 4 | On | 969 | 162 | 70 | 1,099 |
| 8 | Off | 964 | 161 | 69 | 1,099 |
| 8 | On | 964 | 161 | 69 | 1,099 |

Batch 4 gained one accepted token each on nine clips (five with KL).
Batch 8 tied frozen acceptance on all clips. Neither batch size reduced
decoder passes or word errors. KL raised mean training work per clip
from 16 ms to 47–48 ms. At fixed learning rate, larger batches also make
fewer optimizer steps. These results apply to a single speaker and order.
