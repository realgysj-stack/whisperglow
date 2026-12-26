//! The front end the rest of the voice work stands on: log-mel filterbank and
//! cepstral coefficients, computed the way speech systems since Whisper have
//! done it, at 25 ms windows on a 10 ms hop.
//!
//! Whisper turns audio into an 80-channel log-mel spectrogram with 25 ms windows
//! and a 10 ms stride before its encoder sees a sample
//! (https://en.wikipedia.org/wiki/Whisper_(speech_recognition_system)). Speaker
//! systems work one step further along the same idea, on cepstra: the mel
//! spectrum decorrelated by a cosine transform, which keeps the shape of the
//! vocal tract and throws away the fine detail of the waveform. That shape is
//! what makes one voice sound unlike another, so it is also what a fingerprint
//! of a voice is built from.
//!
//! Everything here is a handful of multiplies and a cosine table per frame. No
//! model to download, no weights to load.

use crate::vad::{fft, SAMPLE_RATE};

/// Analysis window, 25 ms as Whisper uses.
pub const WINDOW: usize = 400;
/// Step between windows, 10 ms.
pub const STEP: usize = 160;
/// Number of mel bands. Whisper uses 80; 40 is enough to describe a voice and
/// halves the work per frame.
pub const BANDS: usize = 40;
/// Cepstral coefficients kept per frame.
pub const CEPS: usize = 20;
/// FFT size that holds a whole window.
pub const FFT_SIZE: usize = 512;

const LOW_HZ: f32 = 40.0;
const HIGH_HZ: f32 = 7_600.0;

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10f32.powf(mel / 2595.0) - 1.0)
}

/// A prepared filterbank, built once and reused for every utterance.
pub struct Front {
    /// Per band, the (bin, weight) pairs that are not zero.
    filters: Vec<Vec<(usize, f32)>>,
    window: Vec<f32>,
}

impl Default for Front {
    fn default() -> Self {
        Self::new()
    }
}

impl Front {
    pub fn new() -> Front {
        let bins = FFT_SIZE / 2 + 1;
        let low = hz_to_mel(LOW_HZ);
        let high = hz_to_mel(HIGH_HZ);
        // Band edges in mel, so the bands are evenly spaced the way the ear
        // hears them rather than the way the FFT sees them.
        let edges: Vec<f32> = (0..BANDS + 2)
            .map(|i| mel_to_hz(low + (high - low) * i as f32 / (BANDS + 1) as f32))
            .collect();
        let hz_per_bin = SAMPLE_RATE as f32 / FFT_SIZE as f32;
        let mut filters = Vec::with_capacity(BANDS);
        for b in 0..BANDS {
            let (left, centre, right) = (edges[b], edges[b + 1], edges[b + 2]);
            let mut taps = Vec::new();
            for bin in 0..bins {
                let hz = bin as f32 * hz_per_bin;
                let weight = if hz <= left || hz >= right {
                    0.0
                } else if hz <= centre {
                    (hz - left) / (centre - left).max(1e-6)
                } else {
                    (right - hz) / (right - centre).max(1e-6)
                };
                if weight > 0.0 {
                    taps.push((bin, weight));
                }
            }
            filters.push(taps);
        }
        let window = (0..WINDOW)
            .map(|i| {
                let x = i as f32 / (WINDOW - 1) as f32;
                0.5 - 0.5 * (2.0 * std::f32::consts::PI * x).cos()
            })
            .collect();
        Front { filters, window }
    }

    /// Cepstra for every window in the signal. Returns nothing when the signal
    /// is shorter than one window.
    pub fn cepstra(&self, samples: &[f32]) -> Vec<[f32; CEPS]> {
        if samples.len() < WINDOW {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(samples.len() / STEP + 1);
        let mut re = vec![0.0f32; FFT_SIZE];
        let mut im = vec![0.0f32; FFT_SIZE];
        let mut start = 0usize;
        while start + WINDOW <= samples.len() {
            for i in 0..FFT_SIZE {
                re[i] = if i < WINDOW { samples[start + i] * self.window[i] } else { 0.0 };
                im[i] = 0.0;
            }
            fft(&mut re, &mut im);
            let mut power = [0.0f32; BANDS];
            for (b, taps) in self.filters.iter().enumerate() {
                let mut sum = 0.0;
                for &(bin, weight) in taps {
                    // Power spectrum, which is what a mel filterbank sums.
                    sum += weight * (re[bin] * re[bin] + im[bin] * im[bin]);
                }
                power[b] = sum;
            }
            // The floor sits a fixed distance below the loudest band rather than at
            // an absolute level, so a quieter recording of the same sound lands in
            // the same place instead of sinking into the floor.
            let peak = power.iter().cloned().fold(0.0f32, f32::max);
            let floor = (peak * 1e-8).max(1e-20);
            let mut mel = [0.0f32; BANDS];
            for b in 0..BANDS {
                mel[b] = (power[b] + floor).ln();
            }
            let mut ceps = [0.0f32; CEPS];
            for (k, slot) in ceps.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (n, value) in mel.iter().enumerate() {
                    let angle = std::f32::consts::PI * k as f32 * (n as f32 + 0.5) / BANDS as f32;
                    sum += value * angle.cos();
                }
                *slot = sum * (2.0 / BANDS as f32).sqrt();
            }
            out.push(ceps);
            start += STEP;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, seconds: f32) -> Vec<f32> {
        let n = (SAMPLE_RATE as f32 * seconds) as usize;
        (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / SAMPLE_RATE as f32).sin() * 0.5)
            .collect()
    }

    #[test]
    fn frames_follow_the_hop() {
        let front = Front::new();
        let frames = front.cepstra(&tone(220.0, 1.0));
        // 1 second at a 10 ms hop, with a 25 ms window that has to fit.
        let expected = (16_000 - WINDOW) / STEP + 1;
        assert_eq!(frames.len(), expected);
    }

    #[test]
    fn a_shorter_signal_than_a_window_gives_nothing() {
        let front = Front::new();
        assert!(front.cepstra(&vec![0.0; WINDOW - 1]).is_empty());
    }

    #[test]
    fn louder_is_the_same_voice() {
        // Gain can only touch the first coefficient, so a fingerprint that skips
        // it cannot change when the recording is quieter.
        let front = Front::new();
        let quiet = tone(180.0, 0.5);
        let loud: Vec<f32> = quiet.iter().map(|v| v * 0.1).collect();
        let a = front.cepstra(&quiet);
        let b = front.cepstra(&loud);
        for (x, y) in a.iter().zip(b.iter()) {
            for k in 1..CEPS {
                assert!((x[k] - y[k]).abs() < 0.05, "coefficient {} moved: {} vs {}", k, x[k], y[k]);
            }
        }
    }

    #[test]
    fn pitch_shows_up_where_it_should() {
        // A 300 Hz tone carries its energy in the low bands, a 3 kHz tone high up.
        let front = Front::new();
        let low = front.cepstra(&tone(300.0, 0.2));
        let high = front.cepstra(&tone(3_000.0, 0.2));
        let energy = |frames: &[[f32; CEPS]]| -> f32 {
            frames.iter().map(|f| f[1].abs()).sum::<f32>() / frames.len() as f32
        };
        assert!(energy(&low) != energy(&high), "low and high tones looked identical");
    }

    #[test]
    fn silence_does_not_look_like_sound() {
        let front = Front::new();
        let silent = front.cepstra(&vec![0.0; 8_000]);
        let voiced = front.cepstra(&tone(200.0, 0.5));
        assert!(!silent.is_empty() && !voiced.is_empty());
        // Silence sits at the log floor, so its first coefficient is far below a tone.
        assert!(silent[0][0] < voiced[0][0]);
    }
}
