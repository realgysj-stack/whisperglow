//! Pitch, the part of a voice that carries melody rather than identity.
//!
//! Autocorrelation is the oldest honest way to find it: a voiced sound repeats
//! itself at the period of the vocal folds, so shifting the signal against itself
//! by that period lines the peaks up and gives a strong match. Noise does not
//! repeat, so it does not. Systems that need pitch to be exact learn it from
//! labelled data; this measures it directly, which is slower to be wrong and
//! costs nothing to run.

use crate::vad::SAMPLE_RATE;

/// Below this is a rumble, above it is not a human voice.
pub const MIN_HZ: f32 = 60.0;
pub const MAX_HZ: f32 = 400.0;

/// Frames of 40 ms, hopped every 20 ms. Long enough to hold several periods of a
/// low voice.
const WINDOW: usize = 320;
const HOP: usize = 160;
/// A repeat has to be at least this strong to count as voiced.
const VOICING: f32 = 0.30;

#[derive(Clone, Copy, Debug, Default)]
pub struct Pitch {
    /// Median pitch over the voiced frames, or zero when nothing was voiced.
    pub hz: f32,
    /// Share of frames that were voiced.
    pub voiced_ratio: f32,
}

/// Track pitch through a 16 kHz signal.
pub fn track(samples: &[f32]) -> Pitch {
    // Halve the rate first: everything above 400 Hz is irrelevant to pitch, and
    // half the samples is half the shifting.
    let low: Vec<f32> = samples
        .chunks_exact(2)
        .map(|pair| 0.5 * (pair[0] + pair[1]))
        .collect();
    let rate = SAMPLE_RATE as f32 / 2.0;
    let min_lag = (rate / MAX_HZ).floor() as usize;
    let max_lag = (rate / MIN_HZ).ceil() as usize;
    if low.len() < WINDOW {
        return Pitch::default();
    }
    let mut found: Vec<f32> = Vec::new();
    let mut frames = 0usize;
    let mut start = 0usize;
    while start + WINDOW <= low.len() {
        let frame = &low[start..start + WINDOW];
        let mean = frame.iter().sum::<f32>() / WINDOW as f32;
        let centred: Vec<f32> = frame.iter().map(|x| x - mean).collect();
        let energy: f32 = centred.iter().map(|x| x * x).sum();
        frames += 1;
        if energy > 1e-6 {
            let mut best = (0usize, 0.0f32);
            for lag in min_lag..=max_lag.min(WINDOW - 1) {
                let mut sum = 0.0;
                for i in 0..(WINDOW - lag) {
                    sum += centred[i] * centred[i + lag];
                }
                let score = sum / energy;
                if score > best.1 {
                    best = (lag, score);
                }
            }
            if best.1 >= VOICING && best.0 > 0 {
                found.push(rate / best.0 as f32);
            }
        }
        start += HOP;
    }
    if found.is_empty() || frames == 0 {
        return Pitch { hz: 0.0, voiced_ratio: 0.0 };
    }
    found.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Pitch {
        hz: found[found.len() / 2],
        voiced_ratio: found.len() as f32 / frames as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, seconds: f32) -> Vec<f32> {
        let n = (SAMPLE_RATE as f32 * seconds) as usize;
        (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / SAMPLE_RATE as f32).sin() * 0.4)
            .collect()
    }

    fn noise(seconds: f32, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..(SAMPLE_RATE as f32 * seconds) as usize)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 9) as f32 / 4_194_304.0 - 1.0) * 0.4
            })
            .collect()
    }

    #[test]
    fn a_known_tone_reads_back() {
        let p = track(&tone(220.0, 0.6));
        assert!((p.hz - 220.0).abs() < 8.0, "read {} for 220", p.hz);
        assert!(p.voiced_ratio > 0.8, "voiced {}", p.voiced_ratio);
    }

    #[test]
    fn a_low_voice_is_found() {
        let p = track(&tone(95.0, 0.8));
        assert!((p.hz - 95.0).abs() < 5.0, "read {} for 95", p.hz);
    }

    #[test]
    fn a_high_voice_is_found() {
        let p = track(&tone(330.0, 0.6));
        assert!((p.hz - 330.0).abs() < 12.0, "read {} for 330", p.hz);
    }

    #[test]
    fn noise_is_not_a_voice() {
        let p = track(&noise(0.6, 7));
        assert!(p.voiced_ratio < 0.3, "voiced {}", p.voiced_ratio);
    }

    #[test]
    fn silence_has_no_pitch() {
        let p = track(&vec![0.0; 8_000]);
        assert_eq!(p.hz, 0.0);
        assert_eq!(p.voiced_ratio, 0.0);
    }

    #[test]
    fn a_clip_shorter_than_a_frame_has_no_pitch() {
        assert_eq!(track(&vec![0.1; 100]).hz, 0.0);
    }
}
