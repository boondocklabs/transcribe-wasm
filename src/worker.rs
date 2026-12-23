//! Browser worker. No RefCell borrow is held over an inference await.
use crate::{
    Transcriber, VoiceDetector,
    segment::{Segment, Segmenter},
};
use js_sys::{Float32Array, JSON, Reflect, Uint8Array};
use serde_json::{Value, json};
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    rc::Rc,
};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = postMessage)]
    fn post(value: &JsValue);

    #[wasm_bindgen(js_name = Blob)]
    type Blob;
    #[wasm_bindgen(method, catch, js_name = arrayBuffer)]
    async fn array_buffer(this: &Blob) -> Result<JsValue, JsValue>;
}

async fn bytes(blob: JsValue) -> Result<Vec<u8>, JsValue> {
    if blob.is_instance_of::<js_sys::ArrayBuffer>() {
        return Ok(Uint8Array::new(&blob).to_vec());
    }
    let buffer = blob
        .dyn_into::<Blob>()
        .map_err(|_| JsError::new("Expected a File or Blob"))?
        .array_buffer()
        .await?;
    Ok(Uint8Array::new(&buffer).to_vec())
}

fn get(data: &JsValue, key: &str) -> JsValue {
    Reflect::get(data, &key.into()).unwrap_or_default()
}

fn message(error: JsValue) -> String {
    get(&error, "message")
        .as_string()
        .or_else(|| error.as_string())
        .unwrap_or_else(|| format!("{error:?}"))
}

fn send(value: Value) {
    post(&JSON::parse(&value.to_string()).expect("serialized worker event"));
}

#[cfg(feature = "online")]
fn comparison_limit(data: &JsValue, online: bool) -> usize {
    if !online {
        return 0;
    }
    get(data, "compareDraft")
        .as_f64()
        .unwrap_or_default()
        .clamp(0., 32.) as usize
}

struct Utterance {
    preview: Option<Preview>,
    segment: Segment,
    language: Option<String>,
    clean: Option<bool>,
}

const CHUNK: usize = 320 * 16;
struct Preview {
    draft: crate::SharedDraftStream,
    consumed: usize,
    #[cfg(feature = "online")]
    shadow: Option<crate::SharedDraftStream>,
    #[cfg(feature = "online")]
    generation: u32,
}
struct Stream {
    preview: Option<Preview>,
    previews_enabled: bool,
    #[cfg(feature = "online")]
    adapter: Option<burn_gguf::model::transcribe::Adapter>,
    #[cfg(feature = "online")]
    compare: usize,
    #[cfg(feature = "online")]
    generation: u32,
    id: u32,
    pause: u32,
    language: Option<String>,
    clean: Option<bool>,
    detector: VoiceDetector,
    audio: Segmenter,
    queue: VecDeque<Utterance>,
    finished: bool,
}

impl Stream {
    fn enqueue(&mut self, segment: Segment) {
        let preview = self.preview.take();
        self.queue.push_back(Utterance {
            preview,
            segment,
            language: self.language.clone(),
            clean: self.clean,
        });
    }

    fn frame(&mut self, frame: &[f32]) -> Result<(), JsError> {
        self.detector.predict(frame)?;
        let update = self.audio.push(
            frame,
            self.detector.speaking(),
            self.detector.silence_ms(),
            self.pause,
        );
        if let Some((speaking, start, end)) = update.activity {
            send(json!({"vad":true,"id":self.id,"speaking":speaking,"start":start,"end":end}));
        }
        if update.reset_detector {
            self.detector = VoiceDetector::new();
        }
        if let Some(segment) = update.segment {
            self.enqueue(segment);
        }
        Ok(())
    }
}

#[derive(Default)]
struct SpeechWorker {
    model: RefCell<Option<Rc<Transcriber>>>,
    stream: RefCell<Option<Stream>>,
    busy: Cell<bool>,
}

impl SpeechWorker {
    async fn handle(&self, data: JsValue) {
        let action = get(&data, "vadAction").as_string();
        let id = get(&data, "id").as_f64().unwrap_or_default() as u32;
        if let Some(action) = action {
            if let Err(e) = self.capture(id, &action, &data) {
                send(json!({"error":message(e),"vad":true,"id":id}));
                return;
            }
            if self.busy.get() {
                return;
            }
        } else if self.busy.get() || self.stream.borrow().is_some() {
            send(json!({"error":"Wait for the current operation to finish.","id":id}));
            return;
        } else {
            self.busy.set(true);
            let result = self.request(&data).await;
            self.busy.set(false);
            match result {
                Ok(value) => send(value),
                Err(e) => send(json!({"error":message(e),"id":id})),
            }
        }
        self.drain().await;
    }
}

impl SpeechWorker {
    fn model(&self) -> Result<Rc<Transcriber>, JsError> {
        self.model
            .borrow()
            .clone()
            .ok_or_else(|| JsError::new("Load a Nano GGUF first."))
    }

    async fn request(&self, data: &JsValue) -> Result<Value, JsValue> {
        let blob = get(data, "model");
        if !blob.is_undefined() {
            self.model.take();
            let gguf = bytes(blob).await?;
            let model = if get(data, "backend").as_string().as_deref() == Some("webgpu") {
                #[cfg(feature = "webgpu")]
                {
                    Transcriber::webgpu(gguf).await?
                }
                #[cfg(not(feature = "webgpu"))]
                return Err(JsError::new("WebGPU unavailable. Choose CPU.").into());
            } else {
                Transcriber::new(gguf)?
            };
            let block = model.draft_block();
            #[cfg(feature = "online")]
            let supports = model.0.supports_online();
            #[cfg(not(feature = "online"))]
            let supports = false;
            self.model.replace(Some(Rc::new(model)));
            return Ok(json!({"ready":true,"draftBlock":block,"online":supports}));
        }
        let wav = bytes(get(data, "wav")).await?;
        let text = self
            .model()?
            .transcribe_wav(
                &wav,
                get(data, "language").as_string(),
                get(data, "clean").as_bool(),
            )
            .await?;
        Ok(json!({"text":text,"id":get(data,"id").as_f64()}))
    }

    fn capture(&self, id: u32, action: &str, data: &JsValue) -> Result<(), JsValue> {
        let mut slot = self.stream.borrow_mut();
        if action == "start" {
            let previews_enabled = self.model()?.draft_block().is_some();
            #[cfg(feature = "online")]
            let online = get(data, "online").as_bool().unwrap_or_default();
            #[cfg(feature = "online")]
            let online = online && self.model()?.0.supports_online();
            *slot = Some(Stream {
                #[cfg(feature = "online")]
                adapter: if online {
                    Some(self.model()?.0.new_adapter().map_err(crate::error)?)
                } else {
                    None
                },
                #[cfg(feature = "online")]
                compare: comparison_limit(data, online),
                #[cfg(feature = "online")]
                generation: 0,
                preview: None,
                previews_enabled,
                id,
                pause: get(data, "pauseMs")
                    .as_f64()
                    .unwrap_or(1000.)
                    .clamp(240., 5000.) as u32,
                language: get(data, "language").as_string(),
                clean: get(data, "clean").as_bool(),
                detector: VoiceDetector::new(),
                audio: Segmenter::new(get(data, "iosGpu").as_bool().unwrap_or(false)),
                queue: VecDeque::new(),
                finished: false,
            });
            return Ok(());
        }
        let Some(stream) = slot.as_mut().filter(|s| s.id == id) else {
            return Ok(());
        };
        match action {
            "frame" if !stream.finished => {
                let frame = get(data, "frame")
                    .dyn_into::<Float32Array>()
                    .map_err(|_| JsError::new("Expected Float32Array"))?;
                stream.frame(&frame.to_vec())?;
            }
            "configure" if !stream.finished => {
                // Seal speech under the previous settings, even if another
                // utterance is still decoding. Keep the timeline cursor.
                if let Some(segment) = stream.audio.finish() {
                    stream.enqueue(segment);
                }
                #[cfg(feature = "online")]
                {
                    let online = get(data, "online").as_bool().unwrap_or_default();
                    let online = online && self.model()?.0.supports_online();
                    if online != stream.adapter.is_some() {
                        stream.adapter = if online {
                            Some(self.model()?.0.new_adapter().map_err(crate::error)?)
                        } else {
                            None
                        };
                        stream.generation += 1;
                        stream.compare = comparison_limit(data, online);
                    }
                }
                stream.detector = VoiceDetector::new();
                stream.language = get(data, "language").as_string();
                stream.clean = get(data, "clean").as_bool();
                stream.pause = get(data, "pauseMs")
                    .as_f64()
                    .unwrap_or(1000.)
                    .clamp(240., 5000.) as u32;
            }
            "finish" if !stream.finished => {
                if let Some(segment) = stream.audio.finish() {
                    stream.enqueue(segment);
                }
                stream.finished = true;
            }
            "cancel" => *slot = None,
            _ => (),
        }
        Ok(())
    }

    // Process only complete chunks. A sealed segment always takes priority,
    // and final decoding uses the VAD-trimmed PCM and existing timestamp path.
    async fn preview(&self) -> bool {
        let (id, mut state, pcm, language, clean) = {
            let mut slot = self.stream.borrow_mut();
            let Some(s) = slot.as_mut() else { return false };
            if !s.previews_enabled || !s.queue.is_empty() || s.finished {
                return false;
            }
            let offset = s.preview.as_ref().map_or(0, |p| p.consumed);
            let Some(pcm) = s.audio.preview(offset, CHUNK) else {
                return false;
            };
            let state = match s.preview.take() {
                Some(prev) => prev,
                None => {
                    let Ok(model) = self.model() else {
                        return false;
                    };
                    let Ok(draft) = model.0.shared_draft_stream(CHUNK / 16) else {
                        return false;
                    };
                    #[cfg(feature = "online")]
                    let mut draft = draft;
                    #[cfg(feature = "online")]
                    if let Some(a) = &s.adapter {
                        if draft.attach_adapter(a).is_err() {
                            return false;
                        }
                    }
                    #[cfg(feature = "online")]
                    let shadow = if s.compare > 0 {
                        model.0.shared_draft_stream(CHUNK / 16).ok()
                    } else {
                        None
                    };
                    Preview {
                        draft,
                        consumed: 0,
                        #[cfg(feature = "online")]
                        shadow,
                        #[cfg(feature = "online")]
                        generation: s.generation,
                    }
                }
            };
            (s.id, state, pcm, s.language.clone(), s.clean)
        };
        self.busy.set(true);
        let current = || {
            self.stream
                .borrow()
                .as_ref()
                .is_some_and(|s| s.id == id && s.queue.is_empty() && !s.finished)
        };
        let result = async {
            let before = state.draft.proposal_ids().len();
            let draft = state.draft.push_async(&pcm).await?;
            #[cfg(feature = "online")]
            if let Some(shadow) = &mut state.shadow {
                shadow.push_async(&pcm).await?;
            }
            state.consumed += CHUNK;
            if current() && !draft.ids.is_empty() {
                if state.draft.proposal_ids().len() != before {
                    send(json!({"id":id,"preview":state.draft.proposal_text()?}));
                }
                if state.consumed.is_multiple_of(4 * CHUNK) {
                    let correction = state
                        .draft
                        .decode_async(language.as_deref(), crate::mode(clean), 4)
                        .await?;
                    #[cfg(feature = "online")]
                    if let Some(shadow) = &mut state.shadow {
                        shadow
                            .decode_async(language.as_deref(), crate::mode(clean), 4)
                            .await?;
                    }
                    if current() {
                        send(json!({"id":id,"preview":correction.text,"corrected":true}));
                    }
                }
            }
            Ok::<_, anyhow::Error>(())
        }
        .await;
        self.busy.set(false);
        if let Some(s) = self.stream.borrow_mut().as_mut().filter(|s| s.id == id) {
            // Only one preview can be in flight. If VAD sealed the segment
            // during GPU readback, it is the oldest item in the empty-at-start queue.
            if let Some(sealed) = s.queue.front_mut() {
                if result.is_ok() {
                    sealed.preview = Some(state);
                }
                return true;
            }
            match result {
                Ok(()) => s.preview = Some(state),
                Err(e) => {
                    s.previews_enabled = false;
                    send(json!({"id":id,"preview":"","previewError":e.to_string()}));
                }
            }
        }
        true
    }

    async fn drain(&self) {
        loop {
            if self.preview().await {
                continue;
            }
            let (
                id,
                Utterance {
                    preview,
                    segment,
                    language,
                    clean,
                },
            ) = {
                let mut slot = self.stream.borrow_mut();
                let Some(stream) = slot.as_mut() else { return };
                let Some(segment) = stream.queue.pop_front() else {
                    if stream.finished {
                        send(json!({"vad":true,"id":stream.id,"finished":true}));
                        *slot = None;
                    }
                    return;
                };
                (stream.id, segment)
            };
            self.busy.set(true);
            send(json!({"id":id,"decoding":true}));
            let end = segment.start + segment.pcm.len();
            let proposal = preview.as_ref().map_or(&[][..], |p| p.draft.proposal_ids());
            let result = self
                .decode(&segment.pcm, language.clone(), clean, proposal)
                .await;
            self.busy.set(false);
            if let Err(e) = &result {
                let reason = message(e.clone()).to_ascii_lowercase();
                if reason.contains("device is poisoned")
                    || reason.contains("device lost")
                    || reason.contains("device was lost")
                {
                    // The runtime cannot reuse a destroyed device. Stop before
                    // the next queued decode attempts to create bind groups.
                    self.stream.take();
                    send(json!({"deviceLost":true}));
                    return;
                }
            }
            if self.stream.borrow().as_ref().is_some_and(|s| s.id == id) {
                let (mut event, ids) =
                    result.unwrap_or_else(|e| (json!({"error":message(e)}), vec![]));
                #[cfg(feature = "online")]
                let expected = event["text"].clone();
                #[cfg(not(feature = "online"))]
                drop(ids);
                event["id"] = json!(id);
                event["segment"] = json!([segment.start, end]);
                send(event);
                #[cfg(feature = "online")]
                if let Some(p) = preview
                    && !ids.is_empty()
                    && self
                        .stream
                        .borrow()
                        .as_ref()
                        .is_some_and(|s| s.adapter.is_some() && s.generation == p.generation)
                {
                    self.busy.set(true);
                    if let Some(shadow) = p.shadow {
                        if let Some(s) = self.stream.borrow_mut().as_mut() {
                            s.compare = s.compare.saturating_sub(1);
                        }
                        let reference = burn_gguf::model::transcribe::Correction {
                            ids: ids.clone(),
                            ..Default::default()
                        };
                        if let Ok((frozen, _)) = self
                            .decode(&segment.pcm, language, clean, shadow.proposal_ids())
                            .await
                        {
                            send(json!({
                                "vad":true,"id":id,"frozen":frozen["verification"],
                                "raw":[reference.ordered_matches(p.draft.raw_ids()),
                                       reference.ordered_matches(shadow.raw_ids())],
                                "changed":p.draft.raw_ids()!=shadow.raw_ids(),
                                "same":expected==frozen["text"]
                            }));
                        }
                    }
                    let update = p.draft.adapt(&ids, segment.pcm.len()).await;
                    self.busy.set(false);
                    if let Some(s) = self
                        .stream
                        .borrow_mut()
                        .as_mut()
                        .filter(|s| s.id == id && s.generation == p.generation)
                    {
                        match update {
                            Ok(Some((a, stats))) => {
                                s.adapter = Some(a);
                                send(json!({"vad":true,"id":id,"update":stats}));
                            }
                            Ok(None) => send(json!({"vad":true,"id":id,"skipped":true})),
                            Err(e) => send(json!({"vad":true,"id":id,"updateError":e.to_string()})),
                        }
                    }
                }
            }
        }
    }

    async fn decode(
        &self,
        pcm: &[f32],
        language: Option<String>,
        clean: Option<bool>,
        proposal: &[u32],
    ) -> Result<(Value, Vec<u32>), JsValue> {
        let result = self
            .decode_once(pcm, language.clone(), clean, proposal)
            .await?;
        if !result.0["text"]
            .as_str()
            .is_some_and(crate::repetition::stuck)
        {
            return Ok(result);
        }
        // Retry once with a different prompt, retaining the selected language.
        let retry = self
            .decode_once(pcm, language, Some(!clean.unwrap_or(false)), &[])
            .await?;
        if retry.0["text"]
            .as_str()
            .is_none_or(|s| s.trim().is_empty() || crate::repetition::stuck(s))
        {
            return Err(JsError::new("Repeated decoder output. Try choosing the spoken language or switching processing backends.").into());
        }
        Ok(retry)
    }

    async fn decode_once(
        &self,
        pcm: &[f32],
        language: Option<String>,
        clean: Option<bool>,
        proposal: &[u32],
    ) -> Result<(Value, Vec<u32>), JsValue> {
        let model = self.model()?;
        match model
            .timed_proposal(pcm, language.as_deref(), crate::mode(clean), proposal, 4)
            .await
        {
            Ok(timed) => Ok(timed),
            Err(e) => {
                let err = JsValue::from(e);
                if !get(&err, "message")
                    .as_string()
                    .unwrap_or_default()
                    .contains("timestamps require alignment_tokenizer")
                {
                    return Err(err);
                }
                let text = model.transcribe(pcm, language, clean).await?;
                Ok((json!({"text":text,"textOnly":true}), vec![]))
            }
        }
    }
}

// Trunk generates the module loader. Install the handler only in the named
// inference worker so direct imports of the library keep their own callbacks.
pub fn install() {
    let global = js_sys::global();
    if get(&global, "name").as_string().as_deref() != Some("nano-asr")
        || !get(&global, "document").is_undefined()
    {
        return;
    }
    let worker = Rc::new(SpeechWorker::default());
    let listener = Closure::<dyn FnMut(JsValue)>::new(move |event: JsValue| {
        let worker = worker.clone();
        let data = get(&event, "data");
        wasm_bindgen_futures::spawn_local(async move { worker.handle(data).await });
    });
    Reflect::set(&global, &"onmessage".into(), &listener.into_js_value()).unwrap_throw();
    send(json!({"initialized":true}));
}
