use super::*;
use js_sys::Array;
use wasm_bindgen_futures::JsFuture;
use web_sys::{Blob, HtmlAnchorElement, HtmlDialogElement, HtmlInputElement, ResizeObserver, Url};

pub fn disabled(id: &str, value: bool) {
    el(id)
        .toggle_attribute_with_force("disabled", value)
        .unwrap_throw();
}

fn dialog() -> HtmlDialogElement {
    element("options")
}
fn file() -> HtmlInputElement {
    element("file")
}
fn clean() -> HtmlInputElement {
    element("clean")
}

pub fn install() {
    click("mic", || {
        if with(|app| app.phase == Phase::Live) {
            mute()
        } else {
            with(App::open)
        }
    });
    listen(&window(), "pagehide", |_| with(App::hide));
    listen(&el("text"), "input", |_| with(|app| app.update_text()));
    listen(&el("timeline"), "scroll", |_| {
        with(|app| app.wave.scrolled())
    });
    let resize = Closure::<dyn FnMut()>::new(wave::schedule).into_js_value();
    ResizeObserver::new(resize.unchecked_ref())
        .unwrap_throw()
        .observe(&el("wave"));

    for event in ["pointerover", "focusin", "click"] {
        listen(&el("track"), event, |e| {
            let Some(target) = e.target().and_then(|t| t.dyn_into::<HtmlElement>().ok()) else {
                return;
            };
            if let Some(text) = target
                .closest("button")
                .ok()
                .flatten()
                .and_then(|b| b.get_attribute("aria-label"))
            {
                label("wordTime", &text);
            }
        });
    }
    for event in ["pointerleave", "focusout"] {
        listen(&el("track"), event, |_| {
            label("wordTime", "Select a word to see its time range")
        });
    }

    listen(&el("language"), "change", |_| {
        with(|app| {
            if app.phase == Phase::Live {
                app.configure_stream("configure");
            }
        });
    });
    click("clearCache", || spawn_local(cache::clear()));
    click("settings", || {
        with(|app| {
            select("source").set_value(app.model.name());
            file().set_hidden(!matches!(app.model, Model::Local(_)));
            clean().set_checked(app.clean);
            element::<HtmlInputElement>("online").set_checked(app.online);
            select("pauseMs").set_value(&app.pause.to_string());
            select("backend").set_value(if app.gpu { "webgpu" } else { "cpu" });
        });
        dialog().show_modal().unwrap_throw();
    });
    listen(&el("source"), "change", |_| {
        file().set_hidden(select("source").value() != "GGUF")
    });
    click("close", || dialog().close());
    click("load", || {
        let chosen = match select("source").value().as_str() {
            "GGUF" => {
                let Some(f) = file().files().and_then(|list| list.item(0)) else {
                    file().click();
                    return;
                };
                Model::Local(f)
            }
            "Q8_0" => Model::Q8,
            _ => Model::Q4K,
        };
        let gpu = select("backend").value() == "webgpu";
        dialog().close();
        let finish = with(|app| {
            let pause = select("pauseMs").value().parse().unwrap_or(1000);
            let online = element::<HtmlInputElement>("online").checked() && gpu;
            let changed =
                app.online != online || app.clean != clean().checked() || app.pause != pause;
            app.online = online;
            if !online {
                label("onlineState", "");
            }
            app.clean = clean().checked();
            app.pause = pause;
            if app.worker.is_none() || app.model != chosen || app.gpu != gpu {
                app.model = chosen;
                app.gpu = gpu;
                if app.phase == Phase::Live {
                    app.reload_after_finish = true;
                    return true;
                }
                app.load();
            } else if changed && app.phase == Phase::Live {
                app.configure_stream("configure");
            }
            false
        });
        if finish {
            mute();
        }
    });
    click("discard", || {
        if !window()
            .confirm_with_message("Clear the transcript and waveform?")
            .unwrap_or(false)
        {
            return;
        }
        with(|app| {
            app.wave.clear();
            app.base = 0;
            app.number = 0;
            field().set_value("");
            label("elapsed", "");
            warn("");
            app.phase(app.phase);
        });
    });
    click("save", || {
        if let Err(e) = download() {
            warn(&error_message(&e))
        }
    });
    click("copy", || {
        let clipboard = window().navigator().clipboard();
        if clipboard.is_undefined() {
            return select_text();
        }
        let result = clipboard.write_text(&field().value());
        spawn_local(async move {
            if JsFuture::from(result).await.is_err() {
                return select_text();
            }
            label("copyLabel", "Copied");
            later(1500, || label("copyLabel", "Copy"));
        });
    });
}

fn select_text() {
    field().select();
    warn("The transcript is selected. Use your keyboard to copy it.");
}

fn later(ms: i32, f: impl FnOnce() + 'static) {
    let callback = Closure::once_into_js(f);
    window()
        .set_timeout_with_callback_and_timeout_and_arguments_0(callback.unchecked_ref(), ms)
        .unwrap_throw();
}

fn download() -> Result<(), JsValue> {
    let link: HtmlAnchorElement = window()
        .document()
        .unwrap_throw()
        .create_element("a")?
        .dyn_into()?;
    let parts = Array::of1(&field().value().into());
    let url = Url::create_object_url_with_blob(&Blob::new_with_str_sequence(&parts)?)?;
    link.set_href(&url);
    link.set_download("burn-gguf-transcribe-2-nano-demo.txt");
    link.click();
    later(1000, move || {
        let _ = Url::revoke_object_url(&url);
    });
    Ok(())
}
