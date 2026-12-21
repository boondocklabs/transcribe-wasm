//! Streaming 16 kHz conversion. Keep fractional positions across worklet blocks.
const RATE: u32 = 16_000;
const TAPS: usize = 64;
const PHASES: usize = 64;

pub struct Resampler {
    rate: u32,
    phase: u32,
    history: [f32; TAPS],
    cursor: usize,
    filters: Vec<[f32; TAPS]>,
}

impl Resampler {
    pub fn new(rate: u32) -> Self {
        use std::f64::consts::PI;
        let cutoff = 0.44 * RATE.min(rate) as f64 / rate as f64;
        let filters = (0..PHASES)
            .map(|p| {
                // Windowed sinc, with the center delayed by the fractional offset.
                let mut taps: [f32; TAPS] = std::array::from_fn(|i| {
                    let x = i as f64 - 31. + p as f64 / PHASES as f64;
                    let window = 0.5 - 0.5 * (2. * PI * i as f64 / (TAPS - 1) as f64).cos();
                    let sinc = if x == 0. {
                        2. * cutoff
                    } else {
                        (2. * PI * cutoff * x).sin() / (PI * x)
                    };
                    (window * sinc) as f32
                });
                let gain: f32 = taps.iter().sum();
                taps.iter_mut().for_each(|v| *v /= gain);
                taps
            })
            .collect();
        Self {
            rate,
            phase: 0,
            history: [0.; TAPS],
            cursor: 0,
            filters,
        }
    }

    pub fn push(&mut self, sample: f32, mut output: impl FnMut(f32)) {
        let sample = if sample.is_finite() { sample } else { 0. };
        if self.rate == RATE {
            output(sample);
            return;
        }
        self.history[self.cursor] = sample;
        self.cursor = (self.cursor + 1) % TAPS;
        self.phase += RATE;
        while self.phase >= self.rate {
            self.phase -= self.rate;
            let taps = &self.filters[self.phase as usize * PHASES / RATE as usize];
            let mut sum = 0.;
            for (i, &tap) in taps.iter().enumerate() {
                sum += self.history[(self.cursor + i) % TAPS] * tap;
            }
            output(sum);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tone(rate: u32, hz: f32) -> Vec<f32> {
        let mut converter = Resampler::new(rate);
        let mut out = vec![];
        for i in 0..rate {
            converter.push(
                (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin(),
                |x| out.push(x),
            );
        }
        out
    }
    #[test]
    fn preserves_speech_pitch_and_duration() {
        for rate in [8000, 16000, 44100, 48000] {
            let out = tone(rate, 440.);
            assert_eq!(out.len(), 16000);
            let cycles = out[100..]
                .windows(2)
                .filter(|s| s[0] <= 0. && s[1] > 0.)
                .count();
            assert!(
                (436..=438).contains(&cycles),
                "{rate} Hz produced {cycles} cycles"
            );
        }
    }
    #[test]
    fn filters_aliases() {
        for rate in [44100, 48000] {
            let out = tone(rate, 11000.);
            assert!(out[100..].iter().all(|s| s.abs() < 0.02));
        }
    }
}
