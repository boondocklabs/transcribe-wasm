//! Browser bindings for Cohere Transcribe 2 Nano GGUF checkpoints.
use burn_gguf::model::transcribe::SharedDraftStream;
use burn_gguf::{
    GgufLoader,
    burn::tensor::Device,
    model::transcribe::{TranscribeNano, TranscriptMode},
};
use std::rc::Rc;
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
mod repetition;
mod segment;
mod vad;
#[cfg(target_arch = "wasm32")]
mod worker;
pub use vad::VoiceDetector;

// Calling the linker-generated constructors explicitly gives this module
// reactor semantics. Otherwise wasm-ld wraps every export (including the
// externref bookkeeping for WebGPU handles) in the inventory startup scan.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn initialize() {
    unsafe extern "C" {
        fn __wasm_call_ctors();
    }
    // SAFETY: wasm-bindgen calls this once per instance before JS uses it.
    unsafe { __wasm_call_ctors() };
    worker::install();
}

fn error(e: impl std::fmt::Display) -> JsError {
    JsError::new(&format!("{e:#}"))
}

fn wav(bytes: &[u8]) -> Result<Vec<f32>, JsError> {
    let mut reader = hound::WavReader::new(bytes).map_err(error)?;
    let spec = reader.spec();
    if spec.channels != 1
        || spec.sample_rate != 16000
        || spec.bits_per_sample != 16
        || spec.sample_format != hound::SampleFormat::Int
    {
        return Err(error("expected 16 kHz mono 16-bit PCM WAV"));
    }
    if !(320..=560000).contains(&reader.duration()) {
        return Err(error("expected 20 ms to 35 seconds of audio"));
    }
    reader
        .samples::<i16>()
        .map(|v| v.map(|x| x as f32 / 32768.).map_err(error))
        .collect()
}

#[wasm_bindgen]
pub struct Transcriber(Rc<TranscribeNano>);

#[wasm_bindgen]
impl Transcriber {
    /// Load a complete Nano GGUF once and reuse it for multiple clips.
    #[wasm_bindgen(constructor)]
    pub fn new(gguf: Vec<u8>) -> Result<Self, JsError> {
        console_error_panic_hook::set_once();
        let loader = GgufLoader::from_bytes(gguf).map_err(error)?;
        TranscribeNano::from_gguf(&loader, &Device::flex())
            .map(Rc::new)
            .map(Self)
            .map_err(error)
    }

    /// Initialize WebGPU explicitly. Rejects when no adapter is available.
    #[cfg(feature = "webgpu")]
    #[wasm_bindgen(js_name = webgpu)]
    pub async fn webgpu(gguf: Vec<u8>) -> Result<Self, JsError> {
        use burn_gguf::burn::tensor::wgpu::WgpuBackend;
        console_error_panic_hook::set_once();
        let loader = GgufLoader::from_bytes(gguf).map_err(error)?;
        let device = Device::wgpu_options()
            .graphics_api(WgpuBackend::WebGpu)
            // Keep a replayed decoder step together when submitting WebGPU work.
            .tasks_max(512)
            .init_async()
            .await
            .map_err(error)?;
        TranscribeNano::from_gguf(&loader, &device)
            .map(Rc::new)
            .map(Self)
            .map_err(error)
    }

    /// One-based encoder tap. Undefined for ordinary or timestamp-only GGUFs.
    #[wasm_bindgen(getter,js_name=draftBlock)]
    pub fn draft_block(&self) -> Option<usize> {
        self.0.draft_block()
    }

    /// Create an independent, single-utterance stream without copying weights.
    #[wasm_bindgen(js_name=startDraft)]
    pub fn start_draft(
        &self,
        chunk_ms: usize,
        language: Option<String>,
        clean: Option<bool>,
    ) -> Result<DraftSession, JsError> {
        Ok(DraftSession {
            model: Transcriber(self.0.clone()),
            stream: self.0.shared_draft_stream(chunk_ms).map_err(error)?,
            pcm: Vec::new(),
            language,
            mode: mode(clean),
        })
    }

    /// Normalized mono 16 kHz PCM. Omit language for automatic detection.
    pub async fn transcribe(
        &self,
        pcm: &[f32],
        language: Option<String>,
        clean: Option<bool>,
    ) -> Result<String, JsError> {
        self.0
            .transcribe_async(pcm, language.as_deref(), mode(clean))
            .await
            .map_err(error)
    }

    #[wasm_bindgen(js_name = transcribeWav)]
    pub async fn transcribe_wav(
        &self,
        bytes: &[u8],
        language: Option<String>,
        clean: Option<bool>,
    ) -> Result<String, JsError> {
        self.transcribe(&wav(bytes)?, language, clean).await
    }
}
impl Transcriber {
    async fn timed_proposal(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        mode: TranscriptMode,
        proposal: &[u32],
        width: usize,
    ) -> Result<(serde_json::Value, Vec<u32>), JsError> {
        let (timed, verified) = self
            .0
            .transcribe_timed_with_draft_async(pcm, language, mode, proposal, width)
            .await
            .map_err(error)?;
        let mut output = serde_json::to_value(timed).map_err(error)?;
        if let Some(v) = &verified {
            // Count distinct token positions separately from speculative work.
            // A rejected batch may present the same candidate several times.
            output["verification"] = serde_json::json!({
                "draft_tokens": proposal.len(),
                "final_tokens": v.ids.len(),
                "ordered_matches": v.ordered_matches(proposal),
                "width": width,
                "passes": v.passes,
                "accepted": v.accepted,
                "proposed": v.proposed,
                "decoder_ms": v.decoder_ms,
                "graph_passes": v.graph_passes,
                "greedy_tail": v.greedy_tail,
                "low_acceptance": v.low_acceptance,
            });
        }
        Ok((output, verified.map(|v| v.ids).unwrap_or_default()))
    }
}
#[wasm_bindgen]
impl Transcriber {
    /// Return JSON containing text and word times in seconds.
    #[wasm_bindgen(js_name = transcribeTimed)]
    pub async fn transcribe_timed(
        &self,
        pcm: &[f32],
        language: Option<String>,
        clean: Option<bool>,
    ) -> Result<String, JsError> {
        let result = self
            .0
            .transcribe_with_timestamps_async(pcm, language.as_deref(), mode(clean))
            .await
            .map_err(error)?;
        serde_json::to_string(&result).map_err(error)
    }
}
fn mode(clean: Option<bool>) -> TranscriptMode {
    if clean.unwrap_or(false) {
        TranscriptMode::Clean
    } else {
        TranscriptMode::Verbatim
    }
}

#[wasm_bindgen]
pub struct DraftSession {
    model: Transcriber,
    stream: SharedDraftStream,
    pcm: Vec<f32>,
    language: Option<String>,
    mode: TranscriptMode,
}

#[wasm_bindgen]
impl DraftSession {
    /// Push a full 16 kHz chunk or a short last chunk. Returns cumulative JSON.
    pub async fn push(&mut self, pcm: &[f32]) -> Result<String, JsError> {
        let draft = self.stream.push_async(pcm).await.map_err(error)?;
        self.pcm.extend_from_slice(pcm);
        serde_json::to_string(&draft).map_err(error)
    }

    /// Text for display, retaining the last correction and appending new CTC tokens.
    #[wasm_bindgen(getter)]
    pub fn preview(&self) -> Result<String, JsError> {
        self.stream.proposal_text().map_err(error)
    }

    /// Replace the hypothesis using all accumulated encoder rows.
    pub async fn correct(&mut self, width: usize) -> Result<String, JsError> {
        let result = self
            .stream
            .decode_async(self.language.as_deref(), self.mode, width)
            .await
            .map_err(error)?;
        serde_json::to_string(&result).map_err(error)
    }

    /// Verify the latest proposal and align only the final words.
    #[wasm_bindgen(js_name=finishTimed)]
    pub async fn finish_timed(self, width: usize) -> Result<String, JsError> {
        let result = self
            .model
            .timed_proposal(
                &self.pcm,
                self.language.as_deref(),
                self.mode,
                self.stream.proposal_ids(),
                width,
            )
            .await?;
        Ok(result.0.to_string())
    }

    /// Consume the session and re-encode the original utterance with full context.
    pub async fn finish(self, width: usize) -> Result<String, JsError> {
        let result = self
            .stream
            .finalize_async(&self.pcm, self.language.as_deref(), self.mode, width)
            .await
            .map_err(error)?;
        serde_json::to_string(&result).map_err(error)
    }
}

#[cfg(all(feature = "webgpu", target_arch = "wasm32"))]
mod online_eval;
