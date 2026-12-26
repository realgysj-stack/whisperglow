//! WhisperGlow: fast voice detection you can call over HTTP.
//!
//! The engine is small on purpose. No dependencies, no model download, no
//! runtime to warm up: a request arrives, the audio is measured frame by frame,
//! and segments come back. That is what makes it quick to start on a host like
//! Render and quick to answer once it is running.

pub mod features;
pub mod pitch;
pub mod profile;
pub mod speaker;
pub mod vad;
pub mod wav;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const ENGINE: &str = "whisperglow";

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Format {
    Wav,
    Pcm16,
    F32,
}

impl Format {
    pub fn parse(s: &str) -> Option<Format> {
        match s.to_ascii_lowercase().as_str() {
            "wav" | "wave" | "audio/wav" | "audio/x-wav" => Some(Format::Wav),
            "pcm16" | "s16le" | "raw" => Some(Format::Pcm16),
            "f32" | "float32" => Some(Format::F32),
            _ => None,
        }
    }
}

/// Decode the body and bring it to the engine's shape: mono at 16 kHz.
pub fn samples_of(body: &[u8], format: Format, rate: u32, channels: u16) -> Result<Vec<f32>, String> {
    Ok(match format {
        Format::Wav => wav::to_mono_16k(&wav::decode_wav(body)?),
        Format::Pcm16 => wav::to_mono_16k(&wav::from_pcm16(body, rate, channels)),
        Format::F32 => wav::to_mono_16k(&wav::from_f32(body, rate, channels)),
    })
}

/// Decode the body, bring it to the detector's shape, and measure it.
pub fn analyze(
    body: &[u8],
    format: Format,
    rate: u32,
    channels: u16,
    windows: bool,
) -> Result<vad::Analysis, String> {
    let samples = samples_of(body, format, rate, channels)?;
    Ok(vad::detect(
        &samples,
        vad::Weights::default(),
        vad::Options::new(),
        windows,
    ))
}

/// Decode the body and describe who was speaking, how they sounded and how clean
/// the recording was.
pub fn listen(
    body: &[u8],
    format: Format,
    rate: u32,
    channels: u16,
    same_speaker: f32,
) -> Result<profile::Voice, String> {
    let samples = samples_of(body, format, rate, channels)?;
    Ok(profile::listen(&samples, same_speaker))
}

fn num(v: f32) -> String {
    // Rounding a tiny negative value would print "-0.000", which reads as a bug.
    if !v.is_finite() || v.abs() < 0.0005 {
        "0.000".to_string()
    } else {
        format!("{:.3}", v)
    }
}

/// Hand-built JSON: the shape is fixed and small, so this is faster than
/// pulling in a serialiser and keeps the binary tiny.
pub fn analysis_json(a: &vad::Analysis, windows: bool) -> String {
    let mut out = String::with_capacity(256 + a.segments.len() * 64 + a.frame_prob.len() * 8);
    out.push_str("{\"engine\":\"");
    out.push_str(ENGINE);
    out.push_str("\",\"version\":\"");
    out.push_str(VERSION);
    out.push_str("\",\"sample_rate\":");
    out.push_str(&vad::SAMPLE_RATE.to_string());
    out.push_str(",\"duration\":");
    out.push_str(&num(a.total_seconds));
    out.push_str(",\"speech_seconds\":");
    out.push_str(&num(a.speech_seconds));
    out.push_str(",\"speech_ratio\":");
    out.push_str(&num(a.speech_ratio()));
    out.push_str(",\"segments\":[");
    for (i, s) in a.segments.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"start\":");
        out.push_str(&num(s.start));
        out.push_str(",\"end\":");
        out.push_str(&num(s.end));
        out.push_str(",\"confidence\":");
        out.push_str(&num(s.confidence));
        out.push('}');
    }
    out.push(']');
    if windows {
        out.push_str(",\"windows\":[");
        for (i, p) in a.frame_prob.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&num(*p));
        }
        out.push(']');
    }
    out.push('}');
    out
}

/// JSON for a full description. `against` is another fingerprint to compare
/// with; when it is present the answer says how alike the two voices are.
pub fn voice_json(v: &profile::Voice, against: Option<&[f32]>, same_enough: f32) -> String {
    let mut out = String::with_capacity(512 + v.segments.len() * 96 + v.fingerprint.len() * 10);
    out.push_str("{\"engine\":\"");
    out.push_str(ENGINE);
    out.push_str("\",\"version\":\"");
    out.push_str(VERSION);
    out.push_str("\",\"duration\":");
    out.push_str(&num(v.total_seconds));
    out.push_str(",\"speech_seconds\":");
    out.push_str(&num(v.speech_seconds));
    out.push_str(",\"speech_ratio\":");
    let ratio = if v.total_seconds > 0.0 { v.speech_seconds / v.total_seconds } else { 0.0 };
    out.push_str(&num(ratio));
    out.push_str(",\"speakers\":");
    out.push_str(&v.speakers.to_string());
    out.push_str(",\"snr_db\":");
    out.push_str(&num(v.snr_db));
    out.push_str(",\"pitch_hz\":");
    out.push_str(&num(v.pitch_hz));
    out.push_str(",\"voiced_ratio\":");
    out.push_str(&num(v.voiced_ratio));
    out.push_str(",\"segments\":[");
    for (i, s) in v.segments.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"start\":");
        out.push_str(&num(s.start));
        out.push_str(",\"end\":");
        out.push_str(&num(s.end));
        out.push_str(",\"speaker\":");
        out.push_str(&s.speaker.to_string());
        out.push_str(",\"pitch_hz\":");
        out.push_str(&num(s.pitch_hz));
        out.push_str(",\"snr_db\":");
        out.push_str(&num(s.snr_db));
        out.push_str(",\"similarity\":");
        out.push_str(&num(s.similarity));
        out.push('}');
    }
    out.push(']');
    out.push_str(",\"fingerprint\":[");
    for (i, x) in v.fingerprint.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        // More places than a duration needs: these are short vectors and the
        // difference between two voices lives in the last digits.
        if x.is_finite() && x.abs() >= 0.00005 {
            out.push_str(&format!("{:.5}", x));
        } else {
            out.push_str("0.00000");
        }
    }
    out.push(']');
    if let Some(other) = against {
        let score = speaker::similarity(&v.fingerprint, other);
        out.push_str(",\"comparison\":{\"similarity\":");
        out.push_str(&num(score));
        out.push_str(",\"same_speaker\":");
        out.push_str(if score >= same_enough { "true" } else { "false" });
        out.push('}');
    }
    out.push('}');
    out
}

pub fn error_json(message: &str) -> String {
    let safe: String = message
        .chars()
        .map(|c| match c {
            '"' => '\'',
            '\\' => '/',
            c if (c as u32) < 0x20 => ' ',
            c => c,
        })
        .collect();
    format!("{{\"error\":\"{}\"}}", safe)
}

pub fn health_json() -> String {
    format!(
        "{{\"status\":\"ok\",\"engine\":\"{}\",\"version\":\"{}\"}}",
        ENGINE, VERSION
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_parse() {
        assert_eq!(Format::parse("audio/wav"), Some(Format::Wav));
        assert_eq!(Format::parse("S16LE"), Some(Format::Pcm16));
        assert_eq!(Format::parse("flac"), None);
    }

    #[test]
    fn json_has_the_pieces() {
        let a = vad::Analysis {
            segments: vec![vad::Segment { start: 0.1, end: 0.4, confidence: 0.9 }],
            speech_seconds: 0.3,
            total_seconds: 1.0,
            frame_prob: vec![0.1, 0.9],
        };
        let j = analysis_json(&a, true);
        assert!(j.contains("\"segments\":[{\"start\":0.100,\"end\":0.400,\"confidence\":0.900}]"));
        assert!(j.contains("\"windows\":[0.100,0.900]"));
        let plain = analysis_json(&a, false);
        assert!(!plain.contains("windows"));
    }

    #[test]
    fn errors_cannot_break_the_json() {
        let j = error_json("bad \"thing\"\nhere");
        assert_eq!(j, "{\"error\":\"bad 'thing' here\"}");
    }

    #[test]
    fn a_voice_description_has_the_pieces() {
        let v = profile::Voice {
            segments: vec![profile::VoiceSegment {
                start: 0.2,
                end: 0.8,
                speaker: 1,
                pitch_hz: 132.5,
                snr_db: 21.0,
                similarity: 0.9,
            }],
            speakers: 2,
            speech_seconds: 0.6,
            total_seconds: 1.0,
            snr_db: 18.0,
            pitch_hz: 120.0,
            voiced_ratio: 0.7,
            fingerprint: vec![0.5, -0.5],
        };
        let j = voice_json(&v, None, 0.7);
        assert!(j.contains("\"speakers\":2"));
        assert!(j.contains("\"pitch_hz\":132.500"));
        assert!(j.contains("\"fingerprint\":[0.50000,-0.50000]"));
        assert!(!j.contains("comparison"));
    }

    #[test]
    fn a_comparison_answers_whether_it_is_the_same_voice() {
        let mut v = profile::Voice::default();
        v.fingerprint = vec![1.0, 0.0];
        let alike = voice_json(&v, Some(&[1.0, 0.0]), 0.7);
        assert!(alike.contains("\"same_speaker\":true"), "{}", alike);
        let different = voice_json(&v, Some(&[0.0, 1.0]), 0.7);
        assert!(different.contains("\"same_speaker\":false"), "{}", different);
    }

    #[test]
    fn silence_describes_itself_without_inventing_a_speaker() {
        let body: Vec<u8> = (0..16_000).flat_map(|_| 0i16.to_le_bytes()).collect();
        let v = listen(&body, Format::Pcm16, 16_000, 1, profile::SAME_SPEAKER).expect("listens");
        assert_eq!(v.speakers, 0);
        assert!(v.segments.is_empty());
        assert_eq!(v.fingerprint.len(), speaker::DIM);
    }

    #[test]
    fn raw_pcm_is_measured() {
        let body: Vec<u8> = (0..16_000).flat_map(|_| 0i16.to_le_bytes()).collect();
        let a = analyze(&body, Format::Pcm16, 16_000, 1, false).expect("analyzes");
        assert!(a.segments.is_empty());
    }
}
