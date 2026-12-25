//! WhisperGlow: fast voice detection you can call over HTTP.
//!
//! The engine is small on purpose. No dependencies, no model download, no
//! runtime to warm up: a request arrives, the audio is measured frame by frame,
//! and segments come back. That is what makes it quick to start on a host like
//! Render and quick to answer once it is running.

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

/// Decode the body, bring it to the detector's shape, and measure it.
pub fn analyze(
    body: &[u8],
    format: Format,
    rate: u32,
    channels: u16,
    windows: bool,
) -> Result<vad::Analysis, String> {
    let samples = match format {
        Format::Wav => wav::to_mono_16k(&wav::decode_wav(body)?),
        Format::Pcm16 => wav::to_mono_16k(&wav::from_pcm16(body, rate, channels)),
        Format::F32 => wav::to_mono_16k(&wav::from_f32(body, rate, channels)),
    };
    Ok(vad::detect(
        &samples,
        vad::Weights::default(),
        vad::Options::new(),
        windows,
    ))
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
    fn raw_pcm_is_measured() {
        let body: Vec<u8> = (0..16_000).flat_map(|_| 0i16.to_le_bytes()).collect();
        let a = analyze(&body, Format::Pcm16, 16_000, 1, false).expect("analyzes");
        assert!(a.segments.is_empty());
    }
}
