//! UI-thread microphone owner, separate from the model worker's WASM heap.
use js_sys::{Array, Float32Array, Function, Object, Promise, Reflect};
use std::{cell::RefCell, rc::Rc};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    AudioContext, AudioContextOptions, AudioContextState, AudioWorkletNode,
    AudioWorkletNodeOptions, Blob, BlobPropertyBag, ChannelCountMode, MediaStream,
    MediaStreamAudioSourceNode, MediaStreamConstraints, MediaStreamTrack, MessageEvent,
    MessagePort, Url, Worker,
};

const FRAME: usize = 256;

// Only the processor subclass runs in the browser's AudioWorklet realm.
// Rust handles framing, normalization, peak measurement and worker transfer.
const PROCESSOR: &str = r#"
registerProcessor('microphone', class extends AudioWorkletProcessor {
  process([input]) {
    if (input?.length) this.port.postMessage(input[0]);
    return true;
  }
});
"#;

async fn register_microphone(context: &AudioContext) -> Result<(), JsValue> {
    let worklet = context.audio_worklet()?;
    let options = BlobPropertyBag::new();
    options.set_type("text/javascript");
    let module = Blob::new_with_str_sequence_and_options(&Array::of1(&PROCESSOR.into()), &options)?;
    let url = Url::create_object_url_with_blob(&module)?;
    // Revoke on synchronous addModule errors as well as rejected promises.
    let loaded = async { JsFuture::from(worklet.add_module(&url)?).await }.await;
    Url::revoke_object_url(&url)?;
    loaded.map(|_| ())
}

struct Frames {
    id: u32,
    worker: Worker,
    resampler: crate::resample::Resampler,
    samples: [f32; FRAME],
    used: usize,
}

impl Frames {
    fn push(&mut self, input: &[f32]) -> Result<(), JsValue> {
        for &sample in input {
            // A Web Audio context runs at 8 kHz or higher.
            let mut converted = [0.; 2];
            let mut count = 0;
            self.resampler.push(sample, |v| {
                converted[count] = v;
                count += 1;
            });
            for &v in &converted[..count] {
                self.samples[self.used] = v.clamp(-1., 1.);
                self.used += 1;
                if self.used == FRAME {
                    self.flush()?;
                }
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), JsValue> {
        if self.used == 0 {
            return Ok(());
        }
        let samples = &self.samples[..self.used];
        let peak = samples.iter().fold(0_f32, |max, x| max.max(x.abs()));
        let frame = Float32Array::from(samples);
        let msg = Object::new();
        Reflect::set(&msg, &"vadAction".into(), &"frame".into())?;
        Reflect::set(&msg, &"id".into(), &self.id.into())?;
        Reflect::set(&msg, &"frame".into(), &frame)?;
        self.worker
            .post_message_with_transfer(&msg, &Array::of1(&frame.buffer()))?;
        let count = self.used;
        self.used = 0;
        crate::peak(self.id, count, peak);
        Ok(())
    }
}

pub fn is_ios() -> bool {
    let nav = web_sys::window().unwrap_throw().navigator();
    let ua = nav.user_agent().unwrap_or_default();
    ["iPhone", "iPad", "iPod"]
        .iter()
        .any(|device| ua.contains(device))
        || (ua.contains("Macintosh") && nav.max_touch_points() > 1)
}

// Close the context even if the permission prompt is declined.
struct CaptureContext(AudioContext);
impl Drop for CaptureContext {
    fn drop(&mut self) {
        let _ = self.0.close();
    }
}

pub struct Request {
    context: CaptureContext,
    stream: Promise,
}

// Keep both browser calls on the button's synchronous user-activation stack.
pub fn request() -> Result<Request, JsValue> {
    let devices = crate::window().navigator().media_devices()?;
    if devices.is_undefined() {
        return Err(
            JsError::new("Microphone access requires HTTPS and a supported browser.").into(),
        );
    }
    let options = AudioContextOptions::new();
    // Keep iOS capture at the device rate and resample the actual graph output.
    if !is_ios() {
        options.set_sample_rate(16000.);
    }
    let context = CaptureContext(AudioContext::new_with_context_options(&options)?);
    let constraints = MediaStreamConstraints::new();
    constraints.set_audio_bool(true);
    let stream = devices
        .get_user_media_with_constraints(&constraints)
        .map_err(permission_error)?;
    if let Ok(resume) = context.0.resume() {
        // A browser may defer resume until permission is granted. Retry below.
        wasm_bindgen_futures::spawn_local(async move {
            let _ = JsFuture::from(resume).await;
        });
    }
    Ok(Request { context, stream })
}

fn permission_error(error: JsValue) -> JsValue {
    let name = Reflect::get(&error, &"name".into())
        .ok()
        .and_then(|n| n.as_string());
    if name.as_deref() != Some("NotAllowedError") {
        return error;
    }
    JsError::new(if is_ios() {
        "Check microphone access for your browser in iOS Settings and for this site in the browser, then tap Enable mic."
    } else {
        "Press Enable mic. If no prompt appears, check microphone permissions for this site and browser."
    }).into()
}

struct Input {
    stream: MediaStream,
    _context: CaptureContext,
}
impl Drop for Input {
    fn drop(&mut self) {
        for track in self.stream.get_tracks().iter() {
            let track: MediaStreamTrack = track.unchecked_into();
            track.set_onended(None);
            track.stop();
        }
    }
}

pub struct Microphone {
    _input: Input,
    source: MediaStreamAudioSourceNode,
    node: AudioWorkletNode,
    port: MessagePort,
    _listener: Closure<dyn FnMut(MessageEvent)>,
    frames: Rc<RefCell<Frames>>,
}

impl Drop for Microphone {
    fn drop(&mut self) {
        self.port.set_onmessage(None);
        self.port.close();
        self.node.set_onprocessorerror(None);
        let _ = self.source.disconnect();
        let _ = self.node.disconnect();
    }
}

impl Microphone {
    pub async fn open(
        request: Result<Request, JsValue>,
        worker: Worker,
        id: u32,
        on_end: Function,
    ) -> Result<Microphone, JsValue> {
        let window = crate::window();
        let request = request?;
        let stream = JsFuture::from(request.stream)
            .await
            .map_err(permission_error)?
            .dyn_into::<MediaStream>()?;
        let context = request.context.0.clone();
        let input = Input {
            stream,
            _context: request.context,
        };
        register_microphone(&context).await?;
        if context.state() != AudioContextState::Running {
            let timeout = Promise::new(&mut |resolve, _| {
                let _ =
                    window.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, 1200);
            });
            JsFuture::from(Promise::race(&Array::of2(
                &context.resume()?.into(),
                &timeout,
            )))
            .await?;
            if context.state() != AudioContextState::Running {
                return Err(
                    JsError::new("Press Enable mic to start audio in this browser.").into(),
                );
            }
        }
        let options = AudioWorkletNodeOptions::new();
        options.set_channel_count(1);
        options.set_channel_count_mode(ChannelCountMode::Explicit);
        options.set_number_of_outputs(0);
        let node = AudioWorkletNode::new_with_options(&context, "microphone", &options)?;
        let port = node.port()?;
        let source = context.create_media_stream_source(&input.stream)?;
        let rate = context.sample_rate().round() as u32;
        if rate < 8000 {
            return Err(JsError::new("Unsupported microphone sample rate.").into());
        }
        let frames = Rc::new(RefCell::new(Frames {
            id,
            worker,
            resampler: crate::resample::Resampler::new(rate),
            samples: [0.; FRAME],
            used: 0,
        }));
        let sink = frames.clone();
        let listener = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
            let data: Float32Array = event.data().unchecked_into();
            sink.borrow_mut().push(&data.to_vec()).unwrap_throw();
        });
        source.connect_with_audio_node(&node)?;
        node.set_onprocessorerror(Some(&on_end));
        for track in input.stream.get_audio_tracks().iter() {
            track
                .unchecked_into::<MediaStreamTrack>()
                .set_onended(Some(&on_end));
        }
        port.set_onmessage(Some(listener.as_ref().unchecked_ref()));
        Ok(Self {
            _input: input,
            source,
            node,
            port,
            _listener: listener,
            frames,
        })
    }

    // Consuming self releases the audio graph before the caller finalizes VAD.
    pub fn stop(self) -> Result<(), JsValue> {
        self.frames.borrow_mut().flush()
    }
}
