//! Paired, predict-before-update benchmark. Reference text never enters the model.
use super::*;
use burn_gguf::model::transcribe::{Adapter, AdapterConfig};
use serde_json::json;

#[wasm_bindgen]
pub struct OnlineEval {
    model: Rc<TranscribeNano>,
    adapters: Vec<Adapter>,
    index: usize,
}

#[wasm_bindgen]
impl OnlineEval {
    #[wasm_bindgen(constructor)]
    pub fn new(model: &Transcriber) -> Result<Self, JsError> {
        Self::configured(model, &[AdapterConfig::default()])
    }

    /// Three independent runs paired with a shared frozen arm.
    #[wasm_bindgen(js_name=compareVariants)]
    pub fn compare_variants(model: &Transcriber) -> Result<Self, JsError> {
        let base = AdapterConfig::default();
        Self::configured(
            model,
            &[
                AdapterConfig {
                    head_rate: base.head_rate / 4.,
                    encoder_rate: base.encoder_rate / 4.,
                    ..base
                },
                AdapterConfig {
                    frozen_kl: 1.,
                    ..base
                },
                AdapterConfig {
                    encoder_rate: 0.,
                    ..base
                },
            ],
        )
    }

    /// One presegmented LibriSpeech utterance, in 16 kHz mono float PCM.
    pub async fn score(&mut self, pcm: &[f32]) -> Result<String, JsError> {
        let count = self.adapters.len() + 1;
        let mut streams = Vec::with_capacity(count);
        let mut raw = vec![String::new(); count];
        let mode = TranscriptMode::Verbatim;
        let lang = Some("en");
        for (slot, text) in raw.iter_mut().enumerate() {
            let mut draft = self.model.shared_draft_stream(320).map_err(error)?;
            if slot > 0 {
                draft
                    .attach_adapter(&self.adapters[slot - 1])
                    .map_err(error)?;
            }
            for (i, chunk) in pcm.chunks(5120).enumerate() {
                let d = draft.push_async(chunk).await.map_err(error)?;
                *text = d.text;
                if (i + 1) % 4 == 0 && (i + 1) * 5120 < pcm.len() && !d.ids.is_empty() {
                    draft.decode_async(lang, mode, 4).await.map_err(error)?;
                }
            }
            streams.push(draft);
        }
        let mut scores = Vec::with_capacity(count);
        scores.resize_with(count, || None);
        for k in 0..count {
            let i = (self.index + k) % count;
            let s = &streams[i];
            scores[i] = Some(s.finalize_async(pcm, lang, mode, 4).await.map_err(error)?);
        }
        let teacher = &scores[0].as_ref().unwrap().ids;
        let mut same = true;
        let mut stats = Vec::with_capacity(count);
        for (i, s) in streams.iter().enumerate() {
            let v = scores[i].as_ref().unwrap();
            same &= teacher == &v.ids;
            stats.push(json!({"raw":raw[i],"preview":s.proposal_text().map_err(error)?,"final":v.text,
                "accepted":v.accepted,"tokens":v.ids.len(),"matches":v.ordered_matches(s.proposal_ids()),
                "raw_matches":v.ordered_matches(s.raw_ids()),"fallback":v.low_acceptance,"passes":v.passes}));
        }
        let mut updates = vec![];
        for (adapter, stream) in self.adapters.iter_mut().zip(&streams[1..]) {
            let update = stream
                .adapt_with_reference(teacher, pcm.len(), Some(&streams[0]))
                .await
                .map_err(error)?;
            updates.push(update.map(|(next, m)| {
                *adapter = next;
                m
            }));
        }
        self.index += 1;
        Ok(json!({"index":self.index,"pair":stats,"same":same,"update":updates[0],"updates":updates}).to_string())
    }
}
impl OnlineEval {
    fn configured(model: &Transcriber, configs: &[AdapterConfig]) -> Result<Self, JsError> {
        let adapters = configs
            .iter()
            .map(|&c| model.0.configured_adapter(c))
            .collect::<anyhow::Result<Vec<_>>>()
            .map_err(error)?;
        Ok(Self {
            model: model.0.clone(),
            adapters,
            index: 0,
        })
    }
}
