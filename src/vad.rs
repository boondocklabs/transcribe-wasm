//! Streaming Earshot voice detection for normalized 16 kHz mono audio.
use wasm_bindgen::prelude::*;

const FRAME: usize = 256; // 16 ms
const ONSET: u32 = 4;
const HANGOVER: u32 = 15;

#[wasm_bindgen]
#[derive(Default)]
pub struct VoiceDetector {
    detector: earshot::Detector,
    voiced: u32,
    quiet: u32,
    detected: bool,
}

#[wasm_bindgen]
impl VoiceDetector {
    /// Create one detector per recording.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Process 256 samples. A shorter final frame is padded with silence.
    pub fn predict(&mut self, pcm: &[f32]) -> Result<f32, JsError> {
        if pcm.is_empty() || pcm.len() > FRAME || !pcm.iter().all(|x| x.abs() <= 1.0) {
            return Err(JsError::new("Expected 1 to 256 normalized mono samples"));
        }
        let mut frame = [0.0; FRAME];
        frame[..pcm.len()].copy_from_slice(pcm);
        let score = self.detector.predict_f32(&frame);
        if score >= 0.5 && !pure_tone(&frame) {
            self.voiced = self.voiced.saturating_add(1);
            self.detected |= self.voiced >= ONSET;
            self.quiet = 0;
        } else {
            self.voiced = 0;
            self.quiet = self.quiet.saturating_add(1);
        }
        Ok(score)
    }

    /// True once this recording has contained sustained voice activity.
    #[wasm_bindgen(getter)]
    pub fn detected(&self) -> bool {
        self.detected
    }

    /// Bridge short gaps so the live indicator stays steady between syllables.
    #[wasm_bindgen(getter)]
    pub fn speaking(&self) -> bool {
        self.detected && self.quiet < HANGOVER
    }

    /// Time without voice since the last positive frame, in milliseconds.
    #[wasm_bindgen(getter, js_name = silenceMs)]
    pub fn silence_ms(&self) -> u32 {
        self.quiet.saturating_mul(16)
    }
}

// A sustained pure tone can score as speech, particularly after a quiet
// lead-in. A sinusoid obeys x[n-1] + x[n+1] = 2 cos(w) x[n]. Reject only
// frames that fit that recurrence to within 0.1% RMS error.
fn pure_tone(frame: &[f32; FRAME]) -> bool {
    let mut energy = 0.0;
    let mut cross = 0.0;
    for x in frame.windows(3) {
        energy += x[1] * x[1];
        cross += x[1] * (x[0] + x[2]);
    }
    if energy == 0.0 {
        return true;
    }
    let factor = cross / energy;
    let residual: f32 = frame
        .windows(3)
        .map(|x| (x[0] + x[2] - factor * x[1]).powi(2))
        .sum();
    residual < 1e-6 * energy
}
