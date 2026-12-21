//! Read the GGUF and start the inference worker in parallel. Browser-native
//! progress events keep the model out of the UI's WASM heap.
use super::{App, Model, el, error_message, label, listen, with};
use js_sys::{Array, ArrayBuffer, Object, Reflect};
use wasm_bindgen::prelude::*;
use web_sys::{
    EventTarget, FileReader, ProgressEvent, Worker, XmlHttpRequest, XmlHttpRequestResponseType,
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

fn watch(
    target: &EventTarget,
    worker: &Worker,
    read: impl Fn(EventTarget) -> Result<JsValue, JsValue> + 'static,
) {
    // A failed worker may have been replaced while its file was still loading.
    let owner = worker.clone();
    listen(target, "progress", move |event| {
        if with(|app| app.worker.as_ref() != Some(&owner)) {
            return;
        }
        let event: ProgressEvent = event.unchecked_into();
        if event.loaded() == 0. {
            return;
        }
        with(|app| {
            if app.loading.waiting.take().is_some() {
                label("stage", &format!("Downloading {}", app.model.name()));
            }
        });
        progress(
            event.loaded(),
            event.length_computable().then(|| event.total()),
        );
    });
    let owner = worker.clone();
    listen(target, "loadend", move |event| {
        with(|app| {
            if app.worker.as_ref() != Some(&owner) {
                return;
            }
            app.loading.waiting = None;
            match read(event.target().unwrap_throw()) {
                Ok(value) if value.is_instance_of::<ArrayBuffer>() => {
                    let buffer: ArrayBuffer = value.unchecked_into();
                    if buffer.byte_length() == 0 {
                        return app.fail("The GGUF file is empty.");
                    }
                    label("amount", &mib(buffer.byte_length() as f64));
                    label("percent", "");
                    label("stage", "Starting inference worker…");
                    el("modelProgress").remove_attribute("value").unwrap_throw();
                    app.loading.bytes = Some(buffer);
                    app.send_when_ready();
                }
                Ok(_) => app.fail("Unable to read the GGUF file."),
                Err(e) => app.fail(&error_message(&e)),
            }
        });
    });
}

pub fn start(loading: &mut Loading, worker: &Worker, model: &Model) -> Result<(), JsValue> {
    if let Model::Local(file) = model {
        progress(0., Some(file.size()));
        label("stage", "Reading local GGUF");
        let reader = FileReader::new()?;
        watch(&reader, worker, |target| {
            target.unchecked_into::<FileReader>().result()
        });
        reader.read_as_array_buffer(file)
    } else {
        progress(0., None);
        let name = model.name();
        label("stage", &format!("Requesting {name} model…"));
        loading.waiting = WaitTimer::start().ok();
        let url = if matches!(model, Model::Q8) {
            "./nano-q8_0.gguf"
        } else {
            "./model.gguf"
        };
        let request = XmlHttpRequest::new()?;
        request.open_with_async("GET", url, true)?;
        request.set_response_type(XmlHttpRequestResponseType::Arraybuffer);
        watch(&request, worker, move |target| {
            let request = target.unchecked_into::<XmlHttpRequest>();
            if !(200..300).contains(&request.status()?) {
                return Err(JsError::new(&format!("{name} model unavailable.")).into());
            }
            request.response()
        });
        request.send()
    }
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
