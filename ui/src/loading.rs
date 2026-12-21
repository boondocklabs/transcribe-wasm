//! Read the GGUF and start the inference worker in parallel. Browser-native
//! progress events keep the model out of the UI's WASM heap.
use super::{App, Model, cache::Hosted, el, error_message, label, with};
use js_sys::{Array, ArrayBuffer, Object, Promise, Reflect, Uint8Array};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{JsFuture, spawn_local};
use web_sys::{
    Blob, FileReader, ProgressEvent, Worker, XmlHttpRequest, XmlHttpRequestResponseType,
};

#[derive(Default)]
pub struct Loading {
    pub initialized: bool,
    bytes: Option<ArrayBuffer>,
    waiting: Option<WaitTimer>,
}

struct WaitTimer {
    id: i32,
    _tick: Closure<dyn FnMut()>,
}

impl Drop for WaitTimer {
    fn drop(&mut self) {
        super::window().clear_interval_with_handle(self.id);
    }
}

impl WaitTimer {
    fn start() -> Result<Self, JsValue> {
        let start = super::now();
        label("amount", "Waiting for the first bytes…");
        let tick = Closure::<dyn FnMut()>::new(move || {
            let seconds = ((super::now() - start) / 1000.).round() as u32;
            label(
                "amount",
                &format!("Waiting for the first bytes · {seconds}s"),
            );
        });
        let id = super::window().set_interval_with_callback_and_timeout_and_arguments_0(
            tick.as_ref().unchecked_ref(),
            1000,
        )?;
        Ok(Self { id, _tick: tick })
    }
}

fn mib(bytes: f64) -> String {
    format!("{:.1} MiB", bytes / 1048576.)
}

fn progress(loaded: f64, total: Option<f64>) {
    let bar = el("modelProgress");
    if let Some(size) = total.filter(|&size| size > 0.) {
        let fraction = (loaded / size).clamp(0., 1.);
        bar.set_attribute("value", &fraction.to_string())
            .unwrap_throw();
        label("percent", &format!("{}%", (fraction * 100.).floor() as u32));
        label("amount", &format!("{} of {}", mib(loaded), mib(size)));
    } else {
        bar.remove_attribute("value").unwrap_throw();
        label("percent", "");
        label("amount", &mib(loaded));
    }
}

fn current(worker: &Worker) -> bool {
    with(|app| app.worker.as_ref() == Some(worker))
}

fn track(worker: &Worker, stage: String) -> Closure<dyn FnMut(ProgressEvent)> {
    let worker = worker.clone();
    Closure::new(move |event: ProgressEvent| {
        if !current(&worker) || event.loaded() == 0. {
            return;
        }
        with(|app| app.loading.waiting = None);
        label("stage", &stage);
        progress(
            event.loaded(),
            event.length_computable().then(|| event.total()),
        );
    })
}

async fn read_blob(worker: &Worker, blob: &Blob, stage: &str) -> Result<ArrayBuffer, JsValue> {
    let reader = FileReader::new()?;
    let callback = track(worker, stage.to_owned());
    reader.set_onprogress(Some(callback.as_ref().unchecked_ref()));
    let done = Promise::new(&mut |resolve, _| reader.set_onloadend(Some(&resolve)));
    reader.read_as_array_buffer(blob)?;
    JsFuture::from(done).await?;
    reader.set_onprogress(None);
    reader.set_onloadend(None);
    reader.result()?.dyn_into()
}

async fn hosted(worker: &Worker, model: Hosted) -> Result<ArrayBuffer, JsValue> {
    let name = model.name;
    if let Ok(blob) = model.read().await {
        if !current(worker) {
            return Err(JsValue::UNDEFINED);
        }
        let stage = format!("Reading cached {name}");
        label("stage", &stage);
        if let Ok(bytes) = read_blob(worker, &blob, &stage).await
            && is_gguf(&bytes)
        {
            label("cacheStatus", &format!("{name} loaded from cache"));
            return Ok(bytes);
        }
    }
    if !current(worker) {
        return Err(JsValue::UNDEFINED);
    }
    progress(0., None);
    label("stage", &format!("Requesting {name} model…"));
    with(|app| app.loading.waiting = WaitTimer::start().ok());
    let request = XmlHttpRequest::new()?;
    request.open_with_async("GET", &model.url(), true)?;
    request.set_response_type(XmlHttpRequestResponseType::Blob);
    let callback = track(worker, format!("Downloading {name}"));
    request.set_onprogress(Some(callback.as_ref().unchecked_ref()));
    let done = Promise::new(&mut |resolve, _| request.set_onloadend(Some(&resolve)));
    request.send()?;
    JsFuture::from(done).await?;
    request.set_onprogress(None);
    request.set_onloadend(None);
    if !current(worker) {
        return Err(JsValue::UNDEFINED);
    }
    with(|app| app.loading.waiting = None);
    if request.status()? != 200 {
        return Err(JsError::new(&format!("{name} model unavailable.")).into());
    }
    let blob = request.response()?.dyn_into::<Blob>()?;
    if !model.valid_size(&blob) {
        return Err(JsError::new("Incomplete model download. Please retry.").into());
    }
    label("stage", "Reading downloaded weights…");
    let bytes = JsFuture::from(blob.array_buffer())
        .await?
        .dyn_into::<ArrayBuffer>()?;
    if !is_gguf(&bytes) {
        return Err(JsError::new("Invalid GGUF download.").into());
    }
    // Put the existing Blob into Cache Storage. Never fetch a second copy.
    label("stage", "Saving model on this device…");
    let saved = model.save(&blob).await.is_ok();
    if current(worker) {
        label(
            "cacheStatus",
            &if saved {
                format!("{name} cached")
            } else {
                "Using model without cache".into()
            },
        );
    }
    Ok(bytes)
}

fn is_gguf(buffer: &ArrayBuffer) -> bool {
    buffer.byte_length() >= 24
        && Uint8Array::new_with_byte_offset_and_length(buffer, 0, 4).to_vec() == b"GGUF"
}

enum Source {
    Local(web_sys::File),
    Hosted(Hosted),
}

pub fn start(worker: &Worker, model: &Model) {
    let worker = worker.clone();
    let source = match model {
        Model::Local(file) => {
            progress(0., Some(file.size()));
            label("stage", "Reading local GGUF");
            label("cacheStatus", "Local file · not cached");
            Source::Local(file.clone())
        }
        _ => {
            progress(0., None);
            label("stage", "Checking model cache…");
            Source::Hosted(Hosted::new(model))
        }
    };
    spawn_local(async move {
        let result = match source {
            Source::Hosted(model) => hosted(&worker, model).await,
            Source::Local(file) => read_blob(&worker, &file, "Reading local GGUF").await,
        };
        with(|app| {
            if app.worker.as_ref() != Some(&worker) {
                return;
            }
            match result {
                Ok(buffer) if buffer.byte_length() > 0 => {
                    label("amount", &mib(buffer.byte_length() as f64));
                    label("percent", "");
                    label("stage", "Starting inference worker…");
                    el("modelProgress").remove_attribute("value").unwrap_throw();
                    app.loading.bytes = Some(buffer);
                    app.send_when_ready();
                }
                Ok(_) => app.fail("The GGUF file is empty."),
                Err(e) => app.fail(&error_message(&e)),
            }
        });
    });
}

impl App {
    pub(super) fn send_when_ready(&mut self) {
        if !self.loading.initialized {
            return;
        }
        let Some(bytes) = self.loading.bytes.take() else {
            return;
        };
        let backend = if self.gpu { "WebGPU" } else { "CPU" };
        label("stage", &format!("Initializing model on {backend}…"));
        let data = Object::new();
        Reflect::set(&data, &"model".into(), &bytes).unwrap_throw();
        Reflect::set(&data, &"backend".into(), &backend.to_lowercase().into()).unwrap_throw();
        let worker = self.worker.as_ref().unwrap_throw();
        if let Err(e) = worker.post_message_with_transfer(&data, &Array::of1(&bytes)) {
            self.fail(&error_message(&e));
        }
    }
}
