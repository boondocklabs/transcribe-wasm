# Transcribe 2 Nano dual-encoder Q4_K

Boondock Labs modified [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) for streaming speech recognition. This is a community checkpoint distributed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

The GGUF adds a fine-tuned copy of the first 12 encoder blocks and a vocabulary CTC projection for provisional tokens. The full original encoder, decoder and alignment heads handle final text and timestamps. Matrix weights use Q4_K, with Q8_0 vocabulary projections and floating-point auxiliary weights. The released checkpoint contains no session adapters. Draft words can change as more speech arrives.

Download `nano-dual-timed-q4_k.gguf` and `SHA256SUMS` from [the release](https://github.com/boondocklabs/transcribe-wasm/releases/tag/nano-dual-q4-k-v1) and run `shasum -a 256 -c SHA256SUMS`. Pages serves the same GGUF as `model.gguf`.
