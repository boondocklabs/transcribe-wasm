//! The waveform has a constant speech scale and one fixed slot per pause.
//! Word timestamps always use the original audio sample clock.
use crate::{el, element, label, window};
use serde_json::Value;
use wasm_bindgen::prelude::*;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, HtmlElement};

const PX: f64 = 240.;
const GAP: f64 = 84.;
const PAD: f64 = 24.;
const MID: f64 = 108.;
const RATE: f64 = 16000.;

// The microphone and worker can deliver several updates in one display frame.
// Keep one reusable callback and paint only when the view needs updating.
thread_local! {
    static PENDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PAINT: Closure<dyn FnMut(f64)> = Closure::new(|timestamp: f64| {
        PENDING.set(false);
        crate::with(|app| app.wave.draw(timestamp));
    });
}

pub fn schedule() {
    if !PENDING.replace(true) {
        PAINT.with(|callback| {
            window()
                .request_animation_frame(callback.as_ref().unchecked_ref())
                .unwrap_throw();
        });
    }
}

#[derive(Default)]
struct Viewport {
    position: f64,
    painted: i32,
    last_frame: Option<f64>,
    reviewing: bool,
    width: i32,
}

impl Viewport {
    fn scrolled(&mut self, timeline: &HtmlElement) {
        let x = timeline.scroll_left();
        if x == self.painted {
            return;
        }
        // A manual scroll takes precedence until the user reaches the live edge.
        self.reviewing = x + timeline.client_width() < timeline.scroll_width() - 8;
        self.painted = x;
        self.position = x as f64;
        self.last_frame = None;
        schedule();
    }

    fn advance(&mut self, timestamp: f64, width: i32) -> f64 {
        let timeline = el("timeline");
        if width != self.width {
            el("track")
                .style()
                .set_property("width", &format!("{width}px"))
                .unwrap_throw();
            self.width = width;
        }
        let target = (timeline.scroll_width() - timeline.client_width()).max(0) as f64;
        if target == 0. {
            self.reviewing = false;
        }
        if !self.reviewing {
            // Frame-rate independent easing, with bounded catch-up for new gaps,
            // pre-roll and bursts of queued detector results. Retain subpixel
            // progress even though scrollLeft is exposed as whole CSS pixels.
            let dt = self
                .last_frame
                .map_or(1000. / 60., |t| timestamp - t)
                .clamp(0., 32.);
            let distance = target - self.position;
            if distance.abs() < 0.5 {
                self.position = target;
                self.last_frame = None;
            } else {
                let step = distance * (1. - (-dt / 80.).exp());
                self.position += step.clamp(-0.62 * dt, 0.62 * dt);
                self.last_frame = Some(timestamp);
                schedule();
            }
            timeline.set_scroll_left(self.position.round() as i32);
        }
        self.painted = timeline.scroll_left();
        PAD - self.painted as f64
    }
}

struct Span {
    start: f64,
    end: f64,
    left: f64,
}
impl Span {
    fn right(&self) -> f64 {
        self.left + (self.end - self.start) * PX
    }
}

#[derive(Default)]
pub struct Wave {
    viewport: Viewport,
    pub samples: usize,
    pub active: bool,
    peaks: Vec<f32>,
    spans: Vec<Span>,
    markers: Vec<f64>,
}

fn stamp(t: f64) -> String {
    let n = (t * 100.).round() as usize;
    format!("{:02}:{:02}.{:02}", n / 6000, n / 100 % 60, n % 100)
}

impl Wave {
    pub fn scrolled(&mut self) {
        self.viewport.scrolled(&el("timeline"));
    }

    pub fn clear(&mut self) {
        el("timeline").set_scroll_left(0);
        *self = Self::default();
        el("track").set_text_content(None);
        el("wordTime").set_hidden(true);
        label("time", "00:00.0");
        schedule();
    }

    pub fn peak(&mut self, count: usize, peak: f32) {
        let index = self.samples / 256;
        if index == self.peaks.len() {
            self.peaks.push(peak)
        } else {
            self.peaks[index] = self.peaks[index].max(peak)
        }
        let old_tenth = (self.samples + 800) / 1600;
        self.samples += count;
        let n = (self.samples + 800) / 1600;
        if old_tenth == n && self.samples != count {
            return;
        }
        label(
            "time",
            &format!("{:02}:{:02}.{}", n / 600, n / 10 % 60, n % 10),
        );
        if !self.active {
            schedule();
        }
    }

    pub fn activity(&mut self, speaking: bool, start: usize, end: usize) {
        if speaking {
            let from = start as f64 / RATE;
            let last = self.spans.last();
            if !self.active && last.is_none_or(|s| from > s.end) {
                let left = last.map_or(if from > 0. { GAP } else { 0. }, |s| s.right() + GAP);
                self.spans.push(Span {
                    start: from,
                    end: from,
                    left,
                });
            }
            self.spans.last_mut().unwrap().end = end as f64 / RATE;
        }
        self.active = speaking;
        schedule();
    }

    fn position(&self, t: f64) -> f64 {
        let i = self.spans.partition_point(|s| s.start <= t);
        let prev = self.spans[..i].last();
        if let Some(s) = prev.filter(|s| t <= s.end) {
            return s.left + (t - s.start) * PX;
        }
        let start = prev.map_or(0., |s| s.end);
        let end = self
            .spans
            .get(i)
            .map_or(self.samples as f64 / RATE, |s| s.start);
        prev.map_or(0., Span::right)
            + GAP * ((t - start) / (end - start).max(1. / RATE)).clamp(0., 1.)
    }

    pub fn words(&mut self, data: &Value, base: usize) {
        let Some(words) = data["words"].as_array() else {
            return;
        };
        let offset = |i: usize| {
            (base + data["segment"][i].as_u64().unwrap_or_default() as usize) as f64 / RATE
        };
        let (start, end) = (offset(0), offset(1));
        let track = el("track");
        let doc = window().document().unwrap_throw();
        for word in words {
            let absolute =
                |key: &str| (start + word[key].as_f64().unwrap_or_default()).clamp(start, end);
            let (from, to) = (absolute("start"), absolute("end"));
            let text = word["text"].as_str().unwrap_or_default();
            let x = self.position(from);
            let width = self.position(to) - x;
            let button: HtmlElement = doc.create_element("button").unwrap_throw().unchecked_into();
            button.set_text_content(Some(text));
            button
                .set_attribute(
                    "aria-label",
                    &format!("{text} · {}–{}", stamp(from), stamp(to)),
                )
                .unwrap_throw();
            let (padding, font) = if width < 38. { (1, 11) } else { (5, 13) };
            button.style().set_css_text(&format!(
                "left:{}px;width:{}px;padding-inline:{padding}px;font-size:{font}px",
                PAD + x,
                (width - 2.).max(1.)
            ));
            if width >= 56. {
                let time = doc.create_element("small").unwrap_throw();
                time.set_text_content(Some(&format!("{from:.2}s")));
                button.append_child(&time).unwrap_throw();
            }
            track.append_child(&button).unwrap_throw();
            self.markers.push(x);
        }
        el("wordTime").set_hidden(self.markers.is_empty());
        label("wordTime", "Select a word to see its time range");
        schedule();
    }

    fn draw(&mut self, timestamp: f64) {
        let canvas: HtmlCanvasElement = element("wave");
        let (w, h) = (canvas.client_width() as f64, canvas.client_height() as f64);
        let dpr = window().device_pixel_ratio();
        let (cw, ch) = ((w * dpr).round() as u32, (h * dpr).round() as u32);
        if canvas.width() != cw || canvas.height() != ch {
            canvas.set_width(cw);
            canvas.set_height(ch);
        }
        let ctx: CanvasRenderingContext2d = canvas
            .get_context("2d")
            .unwrap_throw()
            .unwrap_throw()
            .unchecked_into();
        ctx.set_transform(dpr, 0., 0., dpr, 0., 0.).unwrap_throw();
        ctx.clear_rect(0., 0., w, h);
        let last = self.spans.last();
        let length = last.map_or(0., Span::right)
            + if self.active || self.samples == 0 {
                0.
            } else {
                GAP
            };
        let origin = self
            .viewport
            .advance(timestamp, (length + 2. * PAD).ceil() as i32);
        ctx.set_fill_style_str("#ffffff1a");
        for x in (24..w as i32 - 24).step_by(12) {
            for y in (0..h as i32 - 30).step_by(12) {
                ctx.fill_rect(x as f64, y as f64, 1., 1.);
            }
        }
        ctx.set_fill_style_str("#bdb3e450");
        ctx.fill_rect(PAD, MID, w - 2. * PAD, 1.);
        if self.samples == 0 {
            ctx.set_fill_style_str("#c5b2fa");
            for x in (24..w as i32 - 24).step_by(4) {
                let x = x as f64;
                let level = 4.
                    + 44.
                        * (-((x / w - 0.5) / 0.22).powi(2)).exp()
                        * ((x * 0.46).sin() * (x * 0.11).cos()).abs();
                ctx.fill_rect(x, MID - level, 2.5, 2. * level);
            }
            return;
        }
        ctx.set_text_align("center");
        ctx.set_font("11px ui-monospace,monospace");
        let silence = |left: f64, seconds: f64| {
            let x = left + origin;
            if x + GAP < 0. || x > w {
                return;
            }
            ctx.set_fill_style_str("#29263e");
            ctx.fill_rect(x, 56., GAP, h - 84.);
            ctx.set_fill_style_str("#b8afcf");
            ctx.fill_text("Silence", x + GAP / 2., MID - 4.)
                .unwrap_throw();
            ctx.fill_text(&format!("{seconds:.1}s"), x + GAP / 2., MID + 13.)
                .unwrap_throw();
            ctx.set_fill_style_str("#a79bc566");
            for edge in [x, x + GAP - 1.] {
                for y in (60..h as i32 - 28).step_by(7) {
                    ctx.fill_rect(edge, y as f64, 1., 3.);
                }
            }
        };
        let first = self.spans.partition_point(|s| s.right() + origin < 0.);
        let mut previous = self.spans[..first].last().map_or(0., |s| s.end);
        for span in &self.spans[first..] {
            let x = origin + span.left;
            if span.start > previous {
                silence(span.left - GAP, span.start - previous);
            }
            previous = span.end;
            if x > w {
                break;
            }
            let begin = span.start + (-x / PX).max(0.);
            let end = span.end.min(span.start + (w - x) / PX);
            ctx.set_fill_style_str("#c7afff");
            for i in (begin / 0.016).round() as usize..(end / 0.016).ceil() as usize {
                let at = x + (i as f64 * 0.016 - span.start) * PX;
                let peak = self.peaks.get(i).copied().unwrap_or_default() as f64;
                let size = (peak.sqrt() * 1.35 * 49.).clamp(1.5, 49.);
                ctx.begin_path();
                ctx.round_rect_with_f64(at, MID - size, 2.5, 2. * size, 1.25)
                    .unwrap_throw();
                ctx.fill();
            }
            for tick in (begin * 10.).ceil() as usize..(end * 10.).ceil() as usize {
                let time = tick as f64 / 10.;
                let at = x + (time - span.start) * PX;
                let major = tick % 5 == 0;
                ctx.set_fill_style_str(if major { "#c9c2df" } else { "#ffffff40" });
                ctx.fill_rect(at, h - 27., 1., if major { 7. } else { 4. });
                if major {
                    ctx.fill_text(&format!("{time:.1}s"), at, h - 4.)
                        .unwrap_throw();
                }
            }
        }
        if !self.active {
            silence(
                last.map_or(0., Span::right),
                self.samples as f64 / RATE - last.map_or(0., |s| s.end),
            );
        }
        ctx.set_fill_style_str("#c6acff48");
        let first = self.markers.partition_point(|x| *x + origin < 0.);
        for x in &self.markers[first..] {
            if origin + x > w {
                break;
            }
            ctx.fill_rect(origin + x, 53., 1., h - 81.);
        }
    }
}
