//! Sample offsets always refer to the original 16 kHz input stream.
use std::collections::VecDeque;

const PRE_ROLL: usize = 400 * 16;
const TAIL: usize = 240 * 16;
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
}

impl Segmenter {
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
