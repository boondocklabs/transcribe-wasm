//! Sample offsets always refer to the original 16 kHz input stream.
use std::collections::VecDeque;

const PRE_ROLL: usize = 400 * 16;
const TAIL: usize = 240 * 16;
const IOS_LIMIT: usize = 10 * 16000;
const LIMIT: usize = 35 * 16000 / 256 * 256;

pub struct Segment {
    pub start: usize,
    pub pcm: Vec<f32>,
}

pub struct Update {
    pub activity: Option<(bool, usize, usize)>,
    pub segment: Option<Segment>,
    pub reset_detector: bool,
}

#[derive(Default)]
pub struct Segmenter {
    buffer: VecDeque<f32>,
    cursor: usize,
    last_end: usize,
    speaking: bool,
    active: bool,
    ios_gpu: bool,
}

impl Segmenter {
    pub fn new(ios_gpu: bool) -> Self {
        Self {
            ios_gpu,
            ..Self::default()
        }
    }

    // Prefer a quiet word boundary in the last two seconds. Retain the
    // entire suffix, even when it's longer than the normal pre-roll.
    fn split_ios(&mut self) -> Option<Segment> {
        const WINDOW: usize = 1024;
        let mut best = f32::INFINITY;
        let mut cut = IOS_LIMIT;
        for end in (IOS_LIMIT - 2 * 16000..=IOS_LIMIT).step_by(256) {
            let power = self
                .buffer
                .range(end - WINDOW..end)
                .map(|x| x * x)
                .sum::<f32>();
            if power <= best {
                best = power;
                cut = end - WINDOW / 2;
            }
        }
        let segment = self.emit(self.cursor - self.buffer.len() + cut);
        self.active = true;
        segment
    }

    pub fn push(&mut self, frame: &[f32], speaking: bool, quiet_ms: u32, pause_ms: u32) -> Update {
        let start = if self.active {
            self.cursor
        } else {
            self.cursor - self.buffer.len()
        };
        self.buffer.extend(frame);
        self.cursor += frame.len();
        let activity = (speaking || self.speaking).then_some((speaking, start, self.cursor));
        self.speaking = speaking;
        self.active |= speaking && quiet_ms == 0;
        let reset_detector = self.active && quiet_ms >= pause_ms;
        let segment = if reset_detector {
            // A final short frame is padded only for prediction.
            let trim = (quiet_ms as usize * 16 - TAIL).saturating_sub(256 - frame.len());
            self.emit(self.cursor.saturating_sub(trim))
        } else if self.active && self.ios_gpu && self.buffer.len() >= IOS_LIMIT {
            // If speech has already stopped, don't carry silence alone
            // into another decode when the pause timer expires.
            if quiet_ms > 0 {
                self.emit(self.cursor)
            } else {
                self.split_ios()
            }
        } else if self.active && self.buffer.len() >= LIMIT {
            self.emit(self.cursor)
        } else {
            None
        };
        if !self.active {
            let keep = PRE_ROLL.min(self.cursor - self.last_end);
            self.buffer.drain(..self.buffer.len().saturating_sub(keep));
        }
        Update {
            activity,
            segment,
            reset_detector,
        }
    }

    /// Read a complete chunk without removing audio needed at the endpoint.
    #[cfg(any(test, target_arch = "wasm32"))]
    pub fn preview(&self, offset: usize, len: usize) -> Option<Vec<f32>> {
        let end = offset.checked_add(len)?;
        (self.active && end <= self.buffer.len())
            .then(|| self.buffer.range(offset..end).copied().collect())
    }

    fn emit(&mut self, end: usize) -> Option<Segment> {
        let start = self.cursor - self.buffer.len();
        self.active = false;
        if end < start + 320 {
            return None;
        }
        self.last_end = end;
        Some(Segment {
            start,
            pcm: self.buffer.drain(..end - start).collect(),
        })
    }

    pub fn finish(&mut self) -> Option<Segment> {
        if self.active {
            self.emit(self.cursor)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preroll_short_gap_pause_and_flush() {
        let mut s = Segmenter::default();
        for i in 0..128 {
            let quiet = match i {
                0..50 => i + 1,
                70..80 => i - 69,
                90.. => i - 89,
                _ => 0,
            };
            let update = s.push(&[i as f32; 256], quiet == 0, quiet * 16, 600);
            if i != 127 {
                assert!(update.segment.is_none());
            } else {
                assert!(update.reset_detector);
                let first = update.segment.unwrap();
                assert_eq!(first.start, 25 * 256);
                assert_eq!(first.pcm.len(), 80 * 256);
                assert_eq!(first.pcm[0], 25.);
                assert_eq!(first.pcm.last(), Some(&104.));
            }
        }
        s.push(&[128.; 256], true, 0, 600);
        s.push(&[129.; 128], true, 0, 600);
        let next = s.finish().unwrap();
        assert_eq!(next.start, 105 * 256);
        assert_eq!(next.pcm.len(), 24 * 256 + 128);
        assert_eq!(next.pcm.last(), Some(&129.));
    }

    #[test]
    fn ios_gpu_prefers_quiet_cut_and_preserves_all_samples() {
        let mut s = Segmenter::new(true);
        let mut output = Vec::new();
        let mut input = vec![0.5; IOS_LIMIT * 3];
        let quiet = 560 * 256;
        input[quiet..quiet + 1024].fill(0.);
        for frame in input.chunks_exact(256) {
            if let Some(part) = s.push(frame, true, 0, 1000).segment {
                if output.is_empty() {
                    assert_eq!(part.pcm.len(), quiet + 512);
                }
                assert_eq!(part.start, output.len());
                assert!(part.pcm.len() <= IOS_LIMIT);
                output.extend(part.pcm);
            }
        }
        let last = s.finish().unwrap();
        assert_eq!(last.start, output.len());
        assert!(last.pcm.len() <= IOS_LIMIT);
        output.extend(last.pcm);
        assert_eq!(output, input);
    }

    #[test]
    fn ios_gpu_pause_at_limit_does_not_emit_silence() {
        let mut s = Segmenter::new(true);
        for _ in 1..IOS_LIMIT / 256 {
            assert!(s.push(&[1.; 256], true, 0, 1000).segment.is_none());
        }
        assert_eq!(
            s.push(&[0.; 256], true, 16, 1000)
                .segment
                .unwrap()
                .pcm
                .len(),
            IOS_LIMIT
        );
        assert!(s.finish().is_none());
    }

    #[test]
    fn continuous_speech_and_silence_are_bounded() {
        let mut s = Segmenter::default();
        for _ in 0..3000 {
            s.push(&[0.; 256], false, 5000, 1000);
        }
        assert_eq!(s.buffer.len(), PRE_ROLL);
        assert!(s.finish().is_none());
        let mut s = Segmenter::default();
        for i in 0..2300 {
            let update = s.push(&[1.; 256], true, 0, 1000);
            if let Some(segment) = update.segment {
                assert_eq!(i, 2186);
                assert_eq!(segment.pcm.len(), LIMIT);
            }
        }
        let next = s.finish().unwrap();
        assert_eq!(next.start, LIMIT);
        assert_eq!(next.pcm.len(), 2300 * 256 - LIMIT);
    }
}

#[test]
fn preview_keeps_endpoint_audio() {
    let mut s = Segmenter::default();
    s.push(&[0.; 256], false, 16, 640);
    assert!(s.preview(0, 256).is_none());
    s.push(&[1.; 256], true, 0, 640);
    assert_eq!(s.preview(256, 256).unwrap(), [1.; 256]);
    assert!(s.preview(512, 256).is_none());
    assert_eq!(s.finish().unwrap().pcm.len(), 512);
    assert!(s.preview(0, 256).is_none());
}
