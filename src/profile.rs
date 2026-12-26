//! Listening to a recording the way a person does: where the speech is, who is
//! speaking, how high the voice sits, and how much room noise there was.
//!
//! This is the shape of a diarization pipeline — voice activity, then a
//! fingerprint per stretch of speech, then clustering into speakers — which is
//! what pyannote's pipeline does with learned components in each slot
//! (https://hal.science/hal-04247212/document, and its streaming form at
//! https://www.pyannote.ai/blog/how-we-built-streaming-diarization). Here each
//! slot is filled by measurement instead of a trained network, so it runs with
//! nothing to load.

use crate::features::Front;
use crate::pitch;
use crate::speaker;
use crate::vad::{self, SAMPLE_RATE};

/// Cosine distance under which two stretches are called the same speaker.
/// Further apart and they stay separate.
pub const SAME_SPEAKER: f32 = 0.04;

/// Where "is this the same voice" balances: the midpoint of the measured equal
/// error rate on the test clips came out at 0.969, so this sits just above it.
pub const SAME_VOICE: f32 = 0.97;

/// A stretch of speech with what was measured about it.
#[derive(Clone, Debug)]
pub struct VoiceSegment {
    pub start: f32,
    pub end: f32,
    pub speaker: usize,
    pub pitch_hz: f32,
    pub snr_db: f32,
    /// How much this stretch sounds like the recording as a whole.
    pub similarity: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Voice {
    pub segments: Vec<VoiceSegment>,
    pub speakers: usize,
    pub speech_seconds: f32,
    pub total_seconds: f32,
    pub snr_db: f32,
    /// Median pitch across the speech, or zero when nothing was voiced.
    pub pitch_hz: f32,
    pub voiced_ratio: f32,
    /// Fingerprint for the whole recording, comparable against another.
    pub fingerprint: Vec<f32>,
}

fn slice(samples: &[f32], start: f32, end: f32) -> &[f32] {
    let a = ((start * SAMPLE_RATE as f32) as usize).min(samples.len());
    let b = ((end * SAMPLE_RATE as f32) as usize).min(samples.len()).max(a);
    &samples[a..b]
}

fn level(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt()
}

fn db(ratio: f32) -> f32 {
    if ratio <= 0.0 {
        0.0
    } else {
        (20.0 * ratio.log10()).clamp(0.0, 60.0)
    }
}

/// Fixed windows of speech, long enough to carry a voice. Returns sample ranges.
///
/// Windows stay inside one uninterrupted stretch of speech. A window laid across
/// a real pause could hold two different people, and a fingerprint of two voices
/// describes neither, so long silences split the audio first.
fn speech_windows(samples: &[f32], segments: &[vad::Segment]) -> Vec<(usize, usize)> {
    const SPAN: f32 = 3.0;
    const STEP: f32 = 1.5;
    /// A pause this long ends a stretch; shorter ones are just talking.
    const BREAK: f32 = 0.35;
    /// Below this there is too little speech to place a voice.
    const SHORTEST: f32 = 0.8;
    let mut runs: Vec<(f32, f32)> = Vec::new();
    for s in segments {
        match runs.last_mut() {
            Some(last) if s.start - last.1 <= BREAK => last.1 = last.1.max(s.end),
            _ => runs.push((s.start, s.end)),
        }
    }
    let total = samples.len() as f32 / SAMPLE_RATE as f32;
    let mut out = Vec::new();
    for (start, end) in runs {
        let length = (end - start).min(total - start);
        if length < SHORTEST {
            continue;
        }
        let span = SPAN.min(length);
        let mut t = start;
        loop {
            let stop = t + span;
            out.push((
                (t * SAMPLE_RATE as f32) as usize,
                ((stop.min(total)) * SAMPLE_RATE as f32) as usize,
            ));
            if stop >= start + length - 0.05 {
                break;
            }
            t += STEP;
        }
    }
    out
}

/// Measure a mono 16 kHz recording.
pub fn listen(samples: &[f32], same_speaker: f32) -> Voice {
    let total_seconds = samples.len() as f32 / SAMPLE_RATE as f32;
    let analysis = vad::detect(samples, vad::Weights::default(), vad::Options::new(), false);
    if analysis.segments.is_empty() {
        return Voice {
            total_seconds,
            snr_db: db(level(samples) / 0.0005),
            fingerprint: speaker::embed(&[]),
            ..Voice::default()
        };
    }
    let front = Front::new();

    // A fingerprint for every stretch of speech, used for the per-segment
    // similarity reading.
    let mut prints: Vec<Vec<f32>> = Vec::with_capacity(analysis.segments.len());
    for s in &analysis.segments {
        prints.push(speaker::embed(&front.cepstra(slice(samples, s.start, s.end))));
    }

    // Speakers are decided from longer windows rather than the segments
    // themselves. A few hundred milliseconds of speech says too little about a
    // voice to place reliably, which is why pyannote embeds fixed windows of
    // several seconds and clusters those
    // (https://hal.science/hal-04247212/document).
    let windows = speech_windows(samples, &analysis.segments);
    let mut labels = vec![0usize; analysis.segments.len()];
    if windows.len() >= 2 {
        let window_prints: Vec<Vec<f32>> = windows
            .iter()
            .map(|(a, b)| speaker::embed(&front.cepstra(&samples[*a..*b])))
            .collect();
        let found = speaker::cluster(&window_prints, same_speaker);
        // Each segment takes the speaker of the window that covers most of it.
        for (i, s) in analysis.segments.iter().enumerate() {
            let (sa, sb) = (
                (s.start * SAMPLE_RATE as f32) as usize,
                (s.end * SAMPLE_RATE as f32) as usize,
            );
            let mut best = (0usize, 0usize);
            for (w, (a, b)) in windows.iter().enumerate() {
                let overlap = sb.min(*b).saturating_sub(sa.max(*a));
                if overlap > best.1 {
                    best = (w, overlap);
                }
            }
            labels[i] = found[best.0];
        }
        // Number them in the order they first speak.
        let mut seen: Vec<usize> = Vec::new();
        for label in labels.iter_mut() {
            match seen.iter().position(|k| k == label) {
                Some(at) => *label = at,
                None => {
                    seen.push(*label);
                    *label = seen.len() - 1;
                }
            }
        }
    } else if let Some(slot) = labels.first_mut() {
        // Too little speech for windows: everything heard is one voice.
        let _ = slot;
    }

    // One fingerprint for the whole recording, pooled over every speech frame so
    // a long turn counts for more than a short one.
    let mut speech: Vec<f32> = Vec::new();
    let mut all = Vec::new();
    for s in &analysis.segments {
        let piece = slice(samples, s.start, s.end);
        speech.extend_from_slice(piece);
        all.extend(front.cepstra(piece));
    }
    let fingerprint = speaker::embed(&all);

    // Room noise from the quiet tenth of the recording, so a pause sets the floor.
    let mut frame_levels: Vec<f32> = samples
        .chunks(vad::FRAME)
        .map(level)
        .filter(|l| *l > 0.0)
        .collect();
    frame_levels.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let noise = if frame_levels.is_empty() {
        0.0005
    } else {
        frame_levels[frame_levels.len() / 10].max(0.0005)
    };

    let mut segments = Vec::with_capacity(analysis.segments.len());
    for (i, s) in analysis.segments.iter().enumerate() {
        let piece = slice(samples, s.start, s.end);
        segments.push(VoiceSegment {
            start: s.start,
            end: s.end,
            speaker: labels[i],
            pitch_hz: pitch::track(piece).hz,
            snr_db: db(level(piece) / noise),
            similarity: speaker::similarity(&prints[i], &fingerprint),
        });
    }
    let speakers = segments.iter().map(|s| s.speaker).max().unwrap_or(0) + 1;
    let track = pitch::track(&speech);
    Voice {
        segments,
        speakers,
        speech_seconds: analysis.speech_seconds,
        total_seconds,
        snr_db: db(level(&speech) / noise),
        pitch_hz: track.hz,
        voiced_ratio: track.voiced_ratio,
        fingerprint,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A voiced signal with syllable-rate swells over a quiet noise floor, the
    /// same shape the detector's own tests use.
    fn voice(fundamental: f32, seconds: f32) -> Vec<f32> {
        let mut seed = 12u32;
        (0..(SAMPLE_RATE as f32 * seconds) as usize)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let env = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 3.0 * t).sin();
                let mut v = 0.0f32;
                for h in 1..=8 {
                    v += (2.0 * std::f32::consts::PI * fundamental * h as f32 * t).sin() / h as f32;
                }
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * 0.004;
                0.25 * env * v + noise
            })
            .collect()
    }

    fn gap(seconds: f32) -> Vec<f32> {
        vec![0.0; (SAMPLE_RATE as f32 * seconds) as usize]
    }

    #[test]
    fn silence_has_no_speakers() {
        let v = listen(&vec![0.0; SAMPLE_RATE], SAME_SPEAKER);
        assert!(v.segments.is_empty());
        assert_eq!(v.speakers, 0);
        assert_eq!(v.fingerprint.len(), speaker::DIM);
    }

    #[test]
    fn one_voice_is_one_speaker() {
        let v = listen(&voice(120.0, 2.0), SAME_SPEAKER);
        assert!(!v.segments.is_empty(), "no speech found");
        assert_eq!(v.speakers, 1);
    }

    #[test]
    fn two_different_voices_are_two_speakers() {
        let mut samples = voice(120.0, 2.0);
        samples.extend(gap(0.7));
        samples.extend(voice(210.0, 2.0));
        let v = listen(&samples, SAME_SPEAKER);
        assert!(v.segments.len() >= 2, "only {} segments", v.segments.len());
        assert_eq!(v.speakers, 2, "found {} speakers", v.speakers);
    }

    #[test]
    fn the_same_voice_twice_is_still_one_speaker() {
        let mut samples = voice(150.0, 1.5);
        samples.extend(gap(0.7));
        samples.extend(voice(150.0, 1.5));
        let v = listen(&samples, SAME_SPEAKER);
        assert_eq!(v.speakers, 1, "split one voice into {} speakers", v.speakers);
    }

    #[test]
    fn pitch_lands_near_the_fundamental() {
        let v = listen(&voice(120.0, 2.0), SAME_SPEAKER);
        assert!(v.pitch_hz > 90.0 && v.pitch_hz < 160.0, "pitch read {}", v.pitch_hz);
    }

    #[test]
    fn noise_gives_a_lower_signal_to_noise_reading_than_clean_speech() {
        let clean = listen(&voice(130.0, 2.0), SAME_SPEAKER);
        let mut noisy = voice(130.0, 2.0);
        let mut seed = 5u32;
        for x in noisy.iter_mut() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *x += ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * 0.05;
        }
        let dirty = listen(&noisy, SAME_SPEAKER);
        assert!(dirty.snr_db < clean.snr_db, "noisy {} was not below clean {}", dirty.snr_db, clean.snr_db);
    }

    #[test]
    fn segments_carry_their_measurements() {
        let v = listen(&voice(140.0, 2.0), SAME_SPEAKER);
        for s in &v.segments {
            assert!(s.end > s.start);
            assert!(s.similarity <= 1.0 && s.similarity >= -1.0);
            assert!(s.snr_db >= 0.0);
            assert!(s.speaker < v.speakers.max(1));
        }
    }
}
