//! Browser bindings for Cohere Transcribe 2 Nano GGUF checkpoints.
use burn_gguf::{
    GgufLoader,
    burn::tensor::Device,
    model::transcribe::{TranscribeNano, TranscriptMode},
};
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
pub struct Transcriber(TranscribeNano);

#[wasm_bindgen]
impl Transcriber {
    /// Load a complete Nano GGUF once and reuse it for multiple clips.
    #[wasm_bindgen(constructor)]
    pub fn new(gguf: Vec<u8>) -> Result<Self, JsError> {
        console_error_panic_hook::set_once();
        let loader = GgufLoader::from_bytes(gguf).map_err(error)?;
        TranscribeNano::from_gguf(&loader, &Device::flex())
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
            .map(Self)
            .map_err(error)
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
