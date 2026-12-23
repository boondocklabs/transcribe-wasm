//! Paired, predict-before-update benchmark. Reference text never enters the model.
use super::*;
use burn_gguf::model::transcribe::{Adapter, AdapterConfig};
use serde_json::json;

#[wasm_bindgen]
pub struct OnlineEval {
    model: Rc<TranscribeNano>,
    adapters: Vec<Adapter>,
    index: usize,
    batches: Vec<usize>,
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

    /// Batch 1 is a reproducibility control for the earlier head-only run.
    #[wasm_bindgen(js_name=compareBatches)]
    pub fn compare_batches(model: &Transcriber) -> Result<Self, JsError> {
        let head = AdapterConfig {
            encoder_rate: 0.,
            ..Default::default()
        };
        let kl = AdapterConfig {
            frozen_kl: 1.,
            ..head
        };
        let mut eval = Self::configured(model, &[head, head, kl, head, kl])?;
        eval.batches = vec![1, 4, 4, 8, 8];
        Ok(eval)
    }

    /// One presegmented LibriSpeech utterance, in 16 kHz mono float PCM.
    pub async fn score(&mut self, pcm: &[f32], last: Option<bool>) -> Result<String, JsError> {
        let count = self.adapters.len() + 1;
        let mut streams = Vec::with_capacity(count);
        let mut raw = vec![String::new(); count];
        let mode = TranscriptMode::Verbatim;
        let lang = Some("en");
        let share = self.batches.iter().any(|&n| n > 1);
        for slot in 0..count {
            let mut draft = self.model.shared_draft_stream(320).map_err(error)?;
            if slot > 0 {
                draft
                    .attach_adapter(&self.adapters[slot - 1])
                    .map_err(error)?;
            }
            streams.push(draft);
        }
        for (i, chunk) in pcm.chunks(5120).enumerate() {
            // Heads see identical frozen hidden rows. Only reuse a verified
            // result when both the audio prefix and the entire proposal match.
            let mut verified = std::collections::HashMap::<Vec<u32>, Vec<u32>>::new();
            for slot in 0..count {
                let (prev, tail) = streams.split_at_mut(slot);
                let draft = &mut tail[0];
                let d = if share && slot > 0 {
                    draft.push_frozen_chunk(&prev[0]).await
                } else {
                    draft.push_async(chunk).await
                }
                .map_err(error)?;
                raw[slot] = d.text;
                if (i + 1) % 4 == 0 && (i + 1) * 5120 < pcm.len() && !d.ids.is_empty() {
                    let proposal = draft.proposal_ids().to_vec();
                    if let Some(ids) = verified.get(&proposal) {
                        draft.use_correction(&proposal, ids).map_err(error)?;
                    } else {
                        let corr = draft.decode_async(lang, mode, 4).await.map_err(error)?;
                        if share {
                            verified.insert(proposal, corr.ids);
                        }
                    }
                }
            }
        }
        let mut scores = Vec::with_capacity(count);
        let mut endpoints =
            std::collections::HashMap::<Vec<u32>, burn_gguf::model::transcribe::Correction>::new();
        scores.resize_with(count, || None);
        for k in 0..count {
            let i = (self.index + k) % count;
            let s = &streams[i];
            scores[i] = Some(if let Some(v) = endpoints.get(s.proposal_ids()) {
                v.clone()
            } else {
                let v = s.finalize_async(pcm, lang, mode, 4).await.map_err(error)?;
                if share {
                    endpoints.insert(s.proposal_ids().to_vec(), v.clone());
                }
                v
            });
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
        for ((adapter, stream), &batch) in self
            .adapters
            .iter_mut()
            .zip(&streams[1..])
            .zip(&self.batches)
        {
            let update = stream
                .adapt_batch(
                    teacher,
                    pcm.len(),
                    Some(&streams[0]),
                    batch,
                    last.unwrap_or_default(),
                )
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
            batches: vec![1; configs.len()],
            adapters,
            index: 0,
        })
    }
}
