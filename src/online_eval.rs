//! Paired, predict-before-update benchmark. Reference text never enters the model.
use super::*;
use burn_gguf::model::transcribe::Adapter;
use serde_json::{Value, json};

#[wasm_bindgen]
pub struct OnlineEval {
    model: Rc<TranscribeNano>,
    adapter: Adapter,
    index: usize,
}

#[wasm_bindgen]
impl OnlineEval {
    #[wasm_bindgen(constructor)]
    pub fn new(model: &Transcriber) -> Result<Self, JsError> {
        Ok(Self {
            adapter: model.0.new_adapter().map_err(error)?,
            model: model.0.clone(),
            index: 0,
        })
    }

    /// One presegmented LibriSpeech utterance, in 16 kHz mono float PCM.
    pub async fn score(&mut self, pcm: &[f32]) -> Result<String, JsError> {
        let mut frozen = self.model.shared_draft_stream(320).map_err(error)?;
        let mut online = self.model.shared_draft_stream(320).map_err(error)?;
        online.attach_adapter(&self.adapter).map_err(error)?;
        let mut raw = [String::new(), String::new()];
        let mode = TranscriptMode::Verbatim;
        let lang = Some("en");
        for (i, chunk) in pcm.chunks(5120).enumerate() {
            for (slot, draft) in [&mut frozen, &mut online].into_iter().enumerate() {
                let d = draft.push_async(chunk).await.map_err(error)?;
                raw[slot] = d.text;
                if (i + 1) % 4 == 0 && (i + 1) * 5120 < pcm.len() && !d.ids.is_empty() {
                    draft.decode_async(lang, mode, 4).await.map_err(error)?;
                }
            }
        }
        let streams = [&frozen, &online];
        let mut stats = [Value::Null, Value::Null];
        let mut teacher = None;
        let mut same = true;
        for k in 0..2 {
            let i = (self.index + k) % 2;
            let s = streams[i];
            let v = s.finalize_async(pcm, lang, mode, 4).await.map_err(error)?;
            stats[i] = json!({"raw":raw[i],"preview":s.proposal_text().map_err(error)?,"final":v.text,
                "accepted":v.accepted,"tokens":v.ids.len(),"matches":v.ordered_matches(s.proposal_ids()),
                "raw_matches":v.ordered_matches(s.raw_ids()),"fallback":v.low_acceptance,"passes":v.passes});
            if let Some(ids) = &teacher {
                same = ids == &v.ids;
            }
            if i == 0 || teacher.is_none() {
                teacher = Some(v.ids)
            }
        }
        let update = online
            .adapt(&teacher.unwrap(), pcm.len())
            .await
            .map_err(error)?;
        let metrics = update.map(|(a, m)| {
            self.adapter = a;
            m
        });
        self.index += 1;
        Ok(json!({"index":self.index,"pair":stats,"same":same,"update":metrics}).to_string())
    }
}
