//! The UI and microphone share one small WASM instance. Model state stays in
//! a separate module worker so CPU inference cannot block DOM events.
mod cache;
mod controls;
mod loading;
mod mic;
mod resample;
mod wave;

use js_sys::{JSON, Reflect};
use mic::Microphone;
use serde_json::{Value, json};
use std::cell::RefCell;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::spawn_local;
use web_sys::{
    Event, EventTarget, File, HtmlElement, HtmlSelectElement, HtmlTextAreaElement, MessageEvent,
    Window, Worker, WorkerOptions, WorkerType,
};

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Phase {
    #[default]
    Loading,
    Opening,
    Live,
    Finishing,
    Muted,
    Failed,
}

#[derive(PartialEq)]
enum Model {
    Q4K,
    Q8,
    Local(File),
}

impl Model {
    fn name(&self) -> &'static str {
        match self {
            Self::Q4K => "Q4_K",
            Self::Q8 => "Q8_0",
            Self::Local(_) => "GGUF",
        }
    }
}

struct App {
    worker: Option<Worker>,
    loading: loading::Loading,
    mic: Option<Microphone>,
    phase: Phase,
    auto_start: bool,
    reload_after_finish: bool,
    gpu: bool,
    model: Model,
    clean: bool,
    online: bool,
    pause: u32,
    id: u32,
    base: usize,
    number: usize,
    started: f64,
    wave: wave::Wave,
}

impl Default for App {
    fn default() -> Self {
        Self {
            worker: None,
            loading: Default::default(),
            mic: None,
            phase: Phase::Loading,
            auto_start: !mic::is_ios(),
            reload_after_finish: false,
            gpu: Reflect::has(&window().navigator(), &"gpu".into()).unwrap_or(false),
            model: Model::Q4K,
            clean: false,
            online: element::<web_sys::HtmlInputElement>("online").checked(),
            pause: 1000,
            id: 0,
            base: 0,
            number: 0,
            started: 0.,
            wave: Default::default(),
        }
    }
}

thread_local! {static APP:RefCell<App>=RefCell::new(App::default());}
fn with<T>(f: impl FnOnce(&mut App) -> T) -> T {
    APP.with_borrow_mut(f)
}
fn window() -> Window {
    web_sys::window().unwrap_throw()
}
fn element<T: JsCast>(id: &str) -> T {
    window()
        .document()
        .unwrap_throw()
        .get_element_by_id(id)
        .unwrap_throw()
        .unchecked_into()
}
fn el(id: &str) -> HtmlElement {
    element(id)
}
fn select(id: &str) -> HtmlSelectElement {
    element(id)
}
fn field() -> HtmlTextAreaElement {
    element("text")
}
fn label(id: &str, text: &str) {
    el(id).set_text_content(Some(text));
}
fn warn(text: &str) {
    label("notice", text);
    el("notice").set_hidden(text.is_empty());
}
fn error_message(e: &JsValue) -> String {
    Reflect::get(e, &"message".into())
        .ok()
        .and_then(|v| v.as_string())
        .or_else(|| e.as_string())
        .unwrap_or_else(|| format!("{e:?}"))
}
fn now() -> f64 {
    window().performance().unwrap_throw().now()
}
fn listen(target: &EventTarget, event: &str, handler: impl FnMut(Event) + 'static) {
    let callback = Closure::<dyn FnMut(Event)>::new(handler).into_js_value();
    target
        .add_event_listener_with_callback(event, callback.unchecked_ref())
        .unwrap_throw();
}
fn click(id: &str, mut handler: impl FnMut() + 'static) {
    listen(&el(id), "click", move |_| handler());
}

#[wasm_bindgen(start)]
pub fn start() {
    controls::install();
    with(|app| {
        wave::schedule();
        if window()
            .location()
            .search()
            .ok()
            .and_then(|query| web_sys::UrlSearchParams::new_with_str(&query).ok())
            .is_some_and(|params| params.has("muted"))
        {
            app.auto_start = false;
        }
        app.load();
    });
}

impl App {
    fn update_text(&self) {
        let count = field().value().split_whitespace().count();
        label(
            "count",
            &format!("{count} word{}", if count == 1 { "" } else { "s" }),
        );
        controls::disabled("save", count == 0);
        controls::disabled("copy", count == 0);
        controls::disabled(
            "discard",
            !matches!(self.phase, Phase::Muted | Phase::Failed)
                || (self.wave.samples == 0 && count == 0),
        );
    }

    fn phase(&mut self, phase: Phase) {
        use Phase::*;
        self.phase = phase;
        if !matches!(phase, Live | Finishing) {
            el("preview").set_hidden(true);
        }
        el("loader").set_hidden(phase != Loading);
        el("timeline").set_hidden(phase == Loading);
        let live = phase == Live;
        let blocked = !matches!(phase, Muted | Failed);
        let status = match phase {
            Loading => "Preparing model",
            Opening => "Opening mic…",
            Live => "Listening…",
            Finishing => "Finishing transcript…",
            Muted => "Mic muted",
            Failed => "Model unavailable",
        };
        label("mode", status);
        el("mode").set_class_name(if live {
            "live"
        } else if blocked {
            ""
        } else {
            "ready"
        });
        controls::disabled("mic", !matches!(phase, Live | Muted));
        el("mic").set_class_name(if live { "live" } else { "" });
        el("muteIcon").set_hidden(!live);
        el("micIcon").set_hidden(live);
        label(
            "micLabel",
            match phase {
                Live => "Mute mic",
                Opening => "Opening mic…",
                Finishing => "Muting…",
                _ if self.wave.samples > 0 => "Unmute mic",
                _ => "Enable mic",
            },
        );
        controls::disabled("settings", blocked && !live);
        controls::disabled("language", blocked && !live);
        field().set_read_only(blocked);
        field().set_placeholder(if live {
            "Listening…"
        } else {
            "Your transcript will appear here as you pause between phrases."
        });
        self.update_text();
    }

    fn fail(&mut self, why: &str) {
        self.loading = Default::default();
        self.reload_after_finish = false;
        self.id += 1;
        self.mic.take();
        if let Some(w) = self.worker.take() {
            w.terminate();
        }
        el("light").set_class_name("");
        label("status", "Model settings");
        self.phase(Phase::Failed);
        warn(&format!(
            "{why} Open Model settings to select a Nano GGUF or switch to CPU."
        ));
    }

    fn load(&mut self) {
        if let Some(w) = self.worker.take() {
            w.terminate();
        }
        warn("");
        label("status", "Loading model…");
        el("light").set_class_name("");
        self.phase(Phase::Loading);
        let options = WorkerOptions::new();
        options.set_type(WorkerType::Module);
        options.set_name("nano-asr");
        let worker = match Worker::new_with_options("./transcribe-wasm_loader.js", &options) {
            Ok(w) => w,
            Err(e) => return self.fail(&error_message(&e)),
        };
        listen(&worker, "error", |event| {
            let error = event.unchecked_into::<web_sys::ErrorEvent>().message();
            with(|app| app.fail(&error));
        });
        listen(&worker, "message", |event| {
            let raw = event.unchecked_into::<MessageEvent>().data();
            let text = JSON::stringify(&raw)
                .unwrap_throw()
                .as_string()
                .unwrap_throw();
            match serde_json::from_str(&text) {
                Ok(data) => with(|app| app.message(data)),
                Err(_) => with(|app| app.fail("Invalid response from worker.")),
            }
        });
        self.loading = Default::default();
        self.worker = Some(worker.clone());
        loading::start(&worker, &self.model);
    }

    fn message(&mut self, data: Value) {
        if data["deviceLost"] == true {
            self.id += 1;
            self.mic.take();
            self.reload_after_finish = false;
            self.auto_start = false;
            label("elapsed", "");
            self.load();
            if self.phase == Phase::Loading {
                warn(
                    "WebGPU disconnected. Pending speech was lost. Unmute after the model reloads to continue.",
                );
            }
            return;
        }
        if data["initialized"] == true {
            self.loading.initialized = true;
            self.send_when_ready();
            return;
        }
        if data["ready"] == true {
            controls::disabled("online", data["online"] != true);
            if data["online"] != true {
                self.online = false;
            }
            label("onlineState", "");
            el("light").set_class_name("on");
            label(
                "status",
                &format!(
                    "{} · {}",
                    if data["draftBlock"].is_number() {
                        "Nano CTC"
                    } else {
                        self.model.name()
                    },
                    if self.gpu { "WebGPU" } else { "CPU" }
                ),
            );
            self.phase(Phase::Muted);
            if self.auto_start {
                self.auto_start = false;
                self.open();
            }
            return;
        }
        if self.phase == Phase::Loading {
            self.fail(
                data["error"]
                    .as_str()
                    .unwrap_or("Model initialization failed."),
            );
            return;
        }
        if data["id"].as_u64() != Some(self.id as u64) {
            return;
        }
        if let Some(step) = data["update"]["step"].as_u64() {
            label("onlineState", &format!(" · {step} updates"));
            return;
        }
        if let Some(err) = data["updateError"].as_str() {
            warn(err);
            return;
        }
        if data.get("frozen").is_some() || data["skipped"] == true {
            return;
        }
        if let Some(text) = data["preview"].as_str() {
            label("preview", text);
            el("preview").set_hidden(text.is_empty());
            el("preview").set_class_name(if data["corrected"] == true {
                "corrected"
            } else {
                ""
            });
            if let Some(e) = data["previewError"].as_str() {
                warn(&format!("Preview unavailable. {e}"));
            }
            return;
        }
        if data["vad"] == true {
            if let Some(e) = data["error"].as_str() {
                self.fail(e);
                return;
            }
            if data["finished"] == true {
                if std::mem::take(&mut self.reload_after_finish) {
                    self.auto_start = true;
                    self.load();
                } else {
                    self.phase(Phase::Muted);
                }
                return;
            }
            let speaking = data["speaking"] == true;
            let sample = |key: &str| self.base + data[key].as_u64().unwrap_or_default() as usize;
            let changed = speaking != self.wave.active;
            self.wave.activity(speaking, sample("start"), sample("end"));
            if changed && self.phase == Phase::Live {
                label(
                    "mode",
                    if speaking {
                        "Speech detected"
                    } else {
                        "Listening…"
                    },
                );
                el("mode").set_class_name(if speaking { "live speaking" } else { "live" });
            }
            return;
        }
        if data["decoding"] == true {
            self.started = now();
            self.number += 1;
            label("elapsed", &format!("Transcribing segment {}…", self.number));
            return;
        }
        el("preview").set_hidden(true);
        if let Some(error) = data["error"].as_str() {
            warn(&format!("Segment {} failed. {error}", self.number));
        } else if let Some(text) = data["text"]
            .as_str()
            .map(str::trim)
            .filter(|t| !t.is_empty())
        {
            let input = field();
            let mut content = input.value();
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(text);
            input.set_value(&content);
            input.set_scroll_top(input.scroll_height());
            if data["textOnly"] == true {
                warn("This model lacks the alignment heads needed for timestamps.");
            }
            self.wave.words(&data, self.base);
            self.update_text();
        }
        label(
            "elapsed",
            &format!(
                "Segment {} · {:.2} s",
                self.number,
                (now() - self.started) / 1000.
            ),
        );
    }

    fn post(&mut self, value: Value) {
        let data = JSON::parse(&value.to_string()).unwrap_throw();
        if let Err(e) = self.worker.as_ref().unwrap_throw().post_message(&data) {
            self.fail(&error_message(&e));
        }
    }

    fn configure_stream(&mut self, action: &str) {
        let code = select("language").value();
        let lang = (!code.is_empty()).then_some(code);
        self.post(json!({"vadAction":action,"id":self.id,"language":lang,"clean":self.clean,"online":self.online && self.gpu,"pauseMs":self.pause,"iosGpu":self.gpu && mic::is_ios()}));
    }

    fn open(&mut self) {
        if self.phase != Phase::Muted {
            return;
        }
        label("onlineState", "");
        self.id += 1;
        let id = self.id;
        let worker = self.worker.clone().unwrap_throw();
        self.phase(Phase::Opening);
        warn("");
        let request = mic::request();
        spawn_local(async move {
            let end = Closure::<dyn FnMut()>::new(move || {
                if with(|app| app.id == id) {
                    mute();
                }
            })
            .into_js_value();
            let result = Microphone::open(request, worker, id, end.unchecked_into()).await;
            with(|app| {
                if id != app.id {
                    return;
                }
                match result {
                    Ok(mic) => {
                        app.mic = Some(mic);
                        app.base = app.wave.samples;
                        app.wave.active = false;
                        app.phase(Phase::Live);
                        app.configure_stream("start");
                    }
                    Err(e) => {
                        app.phase(Phase::Muted);
                        warn(&error_message(&e));
                    }
                }
            });
        });
    }

    fn hide(&mut self) {
        self.auto_start = false;
        self.reload_after_finish = false;
        if matches!(self.phase, Phase::Opening | Phase::Live | Phase::Finishing) {
            self.mic.take();
            self.post(json!({"vadAction":"cancel","id":self.id}));
            self.id += 1;
            self.phase(Phase::Muted);
        }
    }
}

fn peak(id: u32, count: usize, level: f32) {
    with(|app| {
        if id == app.id {
            app.wave.peak(count, level)
        }
    });
}

fn mute() {
    let mic = with(|app| app.mic.take());
    if let Some(mic) = mic {
        // Flushing the last partial frame updates the waveform synchronously.
        let result = mic.stop();
        with(|app| {
            if let Err(e) = result {
                return app.fail(&error_message(&e));
            }
            app.phase(Phase::Finishing);
            app.post(json!({"vadAction":"finish","id":app.id}));
        });
    }
}
