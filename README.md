# transcribe-wasm

**Live demo** · <https://boondocklabs.github.io/transcribe-wasm/>

Run [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
locally in your browser. The demo loads [dual-encoder Q4_K](https://boondocklabs.github.io/transcribe-wasm/model.gguf)
by default for streaming CTC previews and timestamped final transcription.
See the [model notes](MODEL.md) for the checkpoint and license. Open settings to switch to
[Q8_0](https://boondocklabs.github.io/transcribe-wasm/nano-q8_0.gguf).
Only the selected model is downloaded. Audio and transcripts stay on your device.

The app pins [Burn-GGUF](https://github.com/boondocklabs/burn-gguf/tree/nano-wasm-draft)
and its vendored Burn and CubeCL patches to the same Git revision.
Cargo fetches them automatically. The optional Q8_0 model supports final transcription without CTC previews.

## Live CTC preview

Use a joint GGUF with the vocabulary head **and its matching tuned lower
encoder blocks**. Select the file in Settings or set `NANO_MODEL` before
running Trunk. Open `/?muted` to wait for a click before requesting mic access.
The status reads **Nano CTC** when the model contains the draft head.

Earshot starts an utterance with buffered pre-roll. The worker feeds
320 ms chunks to the lower encoder and shows new draft tokens. Every
four chunks it runs the upper encoder on the accumulated rows and verifies
up to four tokens per decoder pass. The preview can change anywhere.
New tokens extend the latest revision. Pending endpoint work takes priority
over previews. At the endpoint the worker snapshots the last correction plus new CTC
tokens. One full-context pass over VAD-trimmed PCM supplies the original
encoder features for both verification and alignment. The decoder checks
up to four proposed tokens per call and corrects mismatches. The timing
heads align the verified words. Empty proposals, repetition retries and
text-only models retain the ordinary final decoder. Only final
text enters the editable transcript, copy and download.

The worker's ready event includes `draftBlock` or null. Preview events
contain `id`, cumulative `preview` text and optional `corrected: true`.
Replace the preview on each event and clear it on the segment result.
A preview error disables previews for that capture session while keeping
the ordinary endpoint path available.

When the endpoint uses speculation, its `verification` object separates
agreement from work. `draft_tokens` counts the candidate IDs at the endpoint.
`ordered_matches` counts the longest common subsequence with the final IDs,
including matches that the online verifier missed. It is computed only after
decoding. `accepted / final_tokens` measures how much of the final output
was supplied by verified candidates. `proposed` counts all candidate slots
evaluated, including retries and positions beyond the first mismatch.
Use `passes` and `decoder_ms` to assess decoder cost.

Packed WebGPU models verify four candidates at a time with a captured
five-row graph. Each replay reads back five predictions. The worker accepts
the matching prefix, updates the draft position and overwrites rejected
cache rows on the next pass. After at least four verification passes,
an average below 0.75 accepted tokens per pass switches the rest of that
decode to the captured greedy graph. The next utterance gets a fresh trial.
`graph_passes` counts verification batches excluding prompt prefill,
`low_acceptance` identifies a threshold exit, and `greedy_tail` counts
tokens generated after switching, including when the draft runs out.

### Online draft adaptation

Online training is excluded from the default build. For an experimental
build, add `data-cargo-features="online"` to the worker link
(`data-type="worker"`) in `web/index.html` and run `trunk build`.
On WebGPU with a timed dual checkpoint, enable **Learn from final
transcripts** in Settings. The option starts off. Turning it off or ending
the mic session discards the adapter. No checkpoint is written. An update
counter appears in Settings.

The original Nano teacher stays frozen. Burn trains rank-8 LoRA factors
for Q, K, V, attention output and both feed-forward down projections in
each of the twelve draft blocks, plus the vocabulary CTC projection.
The worker sends the final text first, then uses its decoder token IDs
as CTC targets. Errors in that text can become training errors. Manual
edits do not change the targets.

Training replays one block at a time with the streaming attention mask.
The worker queues incoming audio during the update, so the next preview
can be delayed. Updates require a verified proposal, a feasible CTC
target and at most 160 draft frames (12.8 seconds). They are skipped if
the preview and endpoint differ by more than three chunks.

For a paired test, send `online: true` and `compareDraft: 10` with
the worker's `start` message. This runs a frozen stream on the same
chunks for up to ten comparisons (maximum 32), adding extra inference
time. Compare the segment's `verification` with the following `frozen`
event. Both are measured before training on that segment. The `raw`
array counts ordered matches against the verified tokens for the adapted
and frozen raw CTC outputs, respectively. The `update` event reports
CTC loss before the step, elapsed milliseconds and active encoder blocks.

### Dual encoder checkpoint

With the optional `cohere_asr_v2.ctc.encoder_block_count` field the worker
can use tuned lower blocks for live drafting while the endpoint pass and
word alignment use the unchanged original encoder. The model must include
both sets of lower weights. For local testing load the local file via Settings
or start the server with

```sh
NANO_MODEL="$PWD/models/nano-dual-timed-q4_k.gguf" trunk serve
```

The local checkpoint is excluded from Git. Its lower encoder copies each
occupy 100,869,120 bytes. The frontend, upper encoder, decoder and alignment
heads are shared. The complete file is 389,800,928 bytes with Q4_K
projections, Q8_0 vocabulary heads and floating-point auxiliary weights.

## Browser model cache

The Rust loader checks Cache Storage for the selected model before making a
request. Each hosted model has one entry, versioned by the SHA-256 embedded
in the page at build time. The loader checks the model size and GGUF header.
Settings shows whether the model was cached. **Clear models** removes both
entries without interrupting the running model. If storage is unavailable,
full or evicted, the loader can still download the model. Local file selections,
mic audio and transcripts never enter this cache.

## Run locally

Run `trunk serve` in this directory and open the URL printed by Trunk
in Chrome. The server binds only to the loopback interface. It serves the
built package and reads `models/nano-dual-timed-q4_k.gguf` by default,
falling back to `models/nano-q4_k.gguf`. Set `NANO_MODEL`
to an alternate absolute path or choose a GGUF in the settings menu.
To enable the hosted Q8_0 option locally, save its download as
`models/nano-q8_0.gguf` before running Trunk.
Use `trunk serve --port 8080` to change the port. No Node.js installation
is required. The staging hook copies available model files into `dist/`.
Check those files before sharing a build. If the default file is missing,
choose a local model in the settings dialog.

On iPhone and iPad, tap **Enable mic** after the model loads. If no prompt
appears, check microphone access for your browser in iOS Settings and for
this site in the browser. Other platforms request access automatically
when the first model is ready. Speak and pause to
append each phrase. **Mute mic** releases the device and finishes pending
speech. Change language or pause settings while listening to finish the
current phrase and continue with the new settings. Switching model or
backend finishes pending speech, pauses capture during loading and tries
to reopen the mic when ready. While muted you can edit or clear the transcript. **Unmute mic** continues the same timeline. Copy and
download save plain text. The browser buffers pre-roll and pending speech
for inference and retains waveform peaks, timings and text. No full audio
recording is saved.

On iOS, the app uses the native audio context rate and resamples to 16 kHz
in Rust. If the decoder produces a long sequence of a single character or
punctuation, the worker retries once with the other clean/verbatim setting.
A second failed result shows a warning and skips that segment.

## CTC word timestamps

Scroll horizontally on the waveform to review aligned words. Hover or focus a word for its full time range. Tap a word to inspect it on a touch screen.

The waveform follows live speech automatically. Each stretch of inactivity
takes one fixed-width **Silence** marker showing its duration. When speech
resumes, the display includes the utterance's pre-roll. CTC word times include
silences while listening and exclude time spent muted.

The app calls `transcribeTimed` for each utterance. Times are model
estimates with boundary refinement when available. Editing the transcript
does not change word positions. Text-only models still produce a transcript.

## Earshot voice detection

Earshot processes 16 ms frames of 16 kHz mono audio. Four consecutive
positive frames activate the speech indicator, which stays on through
gaps shorter than 240 ms. Each utterance includes up to **400 ms of
pre-roll** before activation, bounded by the previous segment's end.
A pause of 1 second closes the utterance, retaining 240 ms of trailing
audio. Choose a pause of 0.6, 1, 1.5 or 2 seconds in settings.

Continuous speech normally splits at the model's 35-second input limit.
On iOS WebGPU, longer segments can cause the browser to lose the GPU
device. The demo limits those segments to 10 seconds and looks for a quiet
point in the last two seconds to reduce mid-word cuts. Segments are decoded
in order. If WebGPU disconnects, the demo keeps completed text, drops
pending speech and reloads the model with the microphone muted.

For custom integrations, instantiate `new VoiceDetector()` from the
initialized WASM module. Call `predict(frame)` on consecutive normalized
mono 16 kHz Float32Array frames of 256 samples each. A shorter last frame
is zero-padded. Read `speaking`, `detected` and `silenceMs` as properties,
then call `free()`. The direct transcription APIs do not apply VAD.

## Build

```sh
rustup target add wasm32-unknown-unknown
cargo install trunk --version 0.21.14 --locked
trunk build                         # release build with WebGPU and CPU
trunk build --no-default-features   # CPU only
trunk serve                         # rebuild and serve locally
```

Trunk selects wasm-bindgen 0.2.129. For offline builds put that CLI
version on PATH and prefetch the Cargo dependencies for both manifests.
Set `CARGO_TARGET_DIR` to a directory on a volume with room for the Burn
build if necessary.

Trunk builds two Rust modules. The `ui/` crate uses `web-sys` for the DOM,
controls, waveform, microphone and model selection. Microphone capture
lives in `ui/src/mic.rs`. A small JavaScript AudioWorklet processor embedded
in that module forwards raw audio blocks to Rust. Hosting policies must
allow `blob:` worklet modules. Rust sends mono 16 kHz frames directly to
the inference worker. The page receives waveform peaks and model results.

Trunk generates the worker loader. `src/worker.rs` installs the message
handler in the dedicated worker named `nano-asr` and signals readiness.
It owns the model, detector and inference queue. `src/segment.rs` maintains
the pre-roll buffer and cuts utterances. Both release profiles optimize
for binary size with LTO and stripped symbols.

## GitHub Pages

Pushes to `main` run [Deploy demo to GitHub Pages](https://github.com/boondocklabs/transcribe-wasm/actions/workflows/pages.yml).
The workflow tests segmentation, builds with `trunk build --release --public-url ./`,
and verifies the model files against the release checksums before publishing `dist/`.

### Rebuild the models

Open [Convert and publish Nano models](https://github.com/boondocklabs/transcribe-wasm/actions/workflows/models.yml)
and select **Run workflow** on `main`. The manual workflow downloads Cohere’s
SafeTensors checkpoint and both tokenizers, checks the weights’ SHA-256,
and builds the `burn-gguf` CPU converter. It uses the Transcribe 2 Nano profile
with Q4_K and Q8_0 matrices, retaining CTC alignment in both files.

Each run saves the pair, checksums and Apache-2.0 license in a versioned
GitHub release, then deploys the site. Later app builds reuse the latest
model release for Q8_0. The default Q4_K is pinned separately in
`.github/workflows/pages.yml` to the trained dual-encoder release.
Converting stock weights does not retrain or replace the drafter. The published [SHA256SUMS](https://boondocklabs.github.io/transcribe-wasm/SHA256SUMS)
uses the filenames served by Pages. To update the sources, edit `HF_REV`,
the checkpoint checksum and `BURN_REV` in `.github/workflows/models.yml`.

## Hosting and worker API

Serve `dist/` over HTTPS or localhost. For a subdirectory, build with `--public-url ./`.
Serve WASM as `application/wasm`. For direct worker use, pass two browser
File objects named `modelFile` and `wavFile`.

```js
const worker = new Worker('./transcribe-wasm_loader.js', { type: 'module', name: 'nano-asr' });
worker.onmessage = ({ data }) => {
  if (data.error) console.error(data.error);
  else if (data.initialized) worker.postMessage({ model: modelFile, backend: 'webgpu' });
  else if (data.ready) worker.postMessage({ wav: wavFile, language: 'en' });
  else console.log(data.text);
};
```

Use `backend: 'cpu'` to explicitly select Flex. Send more WAVs after each
result. Terminate the worker to release its memory. WebGPU requires an available
adapter. Use a trusted Nano GGUF with its tokenizer embedded.

## Weight storage

WebGPU automatically uploads Q4_K and Q8_0 linear matrices as packed GGUF
blocks. CubeCL generates WGSL for projections and embedding lookup. Each
workgroup decodes only the weights it uses and accumulates in f32. The
shader uses 32-bit storage words, so it also works without shader-f16 or
subgroup support. Other supported formats, convolutions, biases and
normalization parameters use dense f32. CPU inference uses dense f32 throughout.

For example, the 16,384 × 1,024 token embedding takes 9 MiB in Q4_K or
17 MiB in Q8_0, compared with 64 MiB in f32. Budget additional memory for
the input file, browser/Wasm copies, temporary tensors and GPU buffers.

On adapters without subgroup support, Nano uses a direct CubeCL kernel for
attention scores and weighted values. This avoids incorrect batched matrix
products observed on iPhone WebGPU. Packed weights and decoder replay stay
enabled.

## WebGPU decoder replay

When the token embedding uses Q4_K or Q8_0, `Transcriber.webgpu` captures
one decoder step per clip and replays it with CubeCL. The GPU keeps a
fixed-size attention cache and feeds predictions back into the next step.
The worker reads up to four new tokens per batch and stops at the first
end-of-text token. Dense embeddings and CPU inference use eager decoding.

The [Q4_K Chrome benchmark](benchmarks/q4-k-chrome-m3-pro-graph.json)
includes the per-clip capture cost and compares against the prior eager
build. Both runs used the same 10.02-second English clip.

## Direct ES module API

```js
import init, { Transcriber } from './transcribe-wasm.js';
await init();
const model = await Transcriber.webgpu(ggufBytes); // or new Transcriber(ggufBytes) for CPU
try {
  console.log(await model.transcribeWav(wavBytes));
  console.log(await model.transcribe(pcm, 'en', true));
  console.log(JSON.parse(await model.transcribeTimed(pcm, 'en')));
} finally {
  model.free();
}
```

Pass model and WAV bytes as Uint8Array. Audio must be mono, 16 kHz and
20 ms to 35 seconds long. WAV input must be 16-bit integer PCM. Raw PCM
is a Float32Array in [-1, 1]. Omit the language for automatic detection.
The optional third argument selects clean transcription when true and
defaults to verbatim. Timed output requires an alignment-enabled checkpoint.

### Streaming from PCM

```js
// Use an initialized Transcriber and a 16 kHz mono Float32Array.
if (model.draftBlock !== undefined) {
  const stream = model.startDraft(320, 'en', false);
  for (let i = 0; i < pcm.length; i += 5120) {
    const draft = JSON.parse(await stream.push(pcm.subarray(i, i + 5120)));
    // draft.ids and draft.text are the raw cumulative CTC result.
    console.log(stream.preview); // last correction plus new tokens
    if ((i + 5120) % 20480 === 0 && draft.ids.length) {
      console.log(JSON.parse(await stream.correct(4)).text);
    }
  }
  console.log(JSON.parse(await stream.finish(4)).text);
}
```

Await calls in order. Use full chunks except for an optional short last
chunk. The session retains up to 35 s of PCM for full-context finalization.
`finish` consumes the session. Call `free()` instead if cancelling.
For alignment-enabled GGUFs use `await stream.finishTimed(4)` in place
of `finish(4)` to get the same JSON format as `transcribeTimed`, plus
`verification` when a proposal was used. This field is also included in
the live segment event. It contains the verification width, decoder passes,
accepted and proposed token counts, and decoder time in milliseconds.
GPU readbacks may include work submitted earlier. Use wall-clock time around
the full call to compare endpoint latency.

Width zero selects greedy decoding. For models without a draft head,
use the ordinary transcription methods above.

## Verify

Run the Rust segmentation tests independently of the model.

```sh
mkdir -p target
rustc --edition 2024 --test src/segment.rs -o target/segment-tests
./target/segment-tests
```
