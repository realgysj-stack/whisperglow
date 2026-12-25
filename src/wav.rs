//! Reading audio in: WAV files of the usual kinds, and bare PCM, brought to the
//! single shape the detector works in (mono, 16 kHz).

pub struct Audio {
    pub samples: Vec<f32>,
    pub rate: u32,
    pub channels: u16,
}

fn u16_at(b: &[u8], i: usize) -> u32 {
    (b[i] as u32) | ((b[i + 1] as u32) << 8)
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    (b[i] as u32) | ((b[i + 1] as u32) << 8) | ((b[i + 2] as u32) << 16) | ((b[i + 3] as u32) << 24)
}

/// Plain PCM WAV only, which is what a caller sending audio to a detector almost
/// always has. Anything exotic is refused with a reason rather than guessed at.
pub fn decode_wav(bytes: &[u8]) -> Result<Audio, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let mut pos = 12usize;
    let mut channels = 1u16;
    let mut rate = 16_000u32;
    let mut bits = 16u16;
    let mut format = 1u16;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32_at(bytes, pos + 4) as usize;
        let body = pos + 8;
        if body > bytes.len() {
            break;
        }
        let end = (body + size).min(bytes.len());
        match id {
            b"fmt " => {
                if end >= body + 16 {
                    format = u16_at(bytes, body) as u16;
                    channels = u16_at(bytes, body + 2) as u16;
                    rate = u32_at(bytes, body + 4);
                    bits = u16_at(bytes, body + 14) as u16;
                }
            }
            b"data" => data = Some(&bytes[body..end]),
            _ => {}
        }
        pos = end + (size & 1);
    }
    let data = data.ok_or_else(|| "WAV has no audio data".to_string())?;
    let channels = channels.max(1);
    let samples = match (format, bits) {
        (1, 16) => data
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32_768.0)
            .collect(),
        (1, 8) => data.iter().map(|b| (*b as f32 - 128.0) / 128.0).collect(),
        (1, 32) => data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)
            .collect(),
        (3, 32) => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        _ => return Err(format!("unsupported WAV format {} at {} bits", format, bits)),
    };
    Ok(Audio { samples, rate: rate.max(1), channels })
}

pub fn from_pcm16(bytes: &[u8], rate: u32, channels: u16) -> Audio {
    let samples = bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32_768.0)
        .collect();
    Audio { samples, rate: rate.max(1), channels: channels.max(1) }
}

pub fn from_f32(bytes: &[u8], rate: u32, channels: u16) -> Audio {
    let samples = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Audio { samples, rate: rate.max(1), channels: channels.max(1) }
}

/// Down to mono, then to 16 kHz. The resampling is linear, which is plenty for
/// detection: it is band energy and shape being measured, not fidelity.
pub fn to_mono_16k(audio: &Audio) -> Vec<f32> {
    let ch = audio.channels.max(1) as usize;
    let mono: Vec<f32> = if ch == 1 {
        audio.samples.clone()
    } else {
        audio
            .samples
            .chunks(ch)
            .map(|c| c.iter().sum::<f32>() / c.len() as f32)
            .collect()
    };
    if audio.rate as usize == crate::vad::SAMPLE_RATE {
        return mono;
    }
    let ratio = crate::vad::SAMPLE_RATE as f32 / audio.rate as f32;
    let out_len = ((mono.len() as f32) * ratio) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = i as f32 / ratio;
        let idx = src.floor() as usize;
        let frac = src - idx as f32;
        let a = mono.get(idx).copied().unwrap_or(0.0);
        let b = mono.get(idx + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav16(samples: &[i16], rate: u32, channels: u16) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&(36 + data_len).to_le_bytes());
        v.extend_from_slice(b"WAVEfmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&channels.to_le_bytes());
        v.extend_from_slice(&rate.to_le_bytes());
        v.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
        v.extend_from_slice(&(channels * 2).to_le_bytes());
        v.extend_from_slice(&16u16.to_le_bytes());
        v.extend_from_slice(b"data");
        v.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            v.extend_from_slice(&s.to_le_bytes());
        }
        v
    }

    #[test]
    fn reads_sixteen_bit_mono() {
        let bytes = wav16(&[0, 16384, -16384, 32767], 16_000, 1);
        let a = decode_wav(&bytes).expect("decodes");
        assert_eq!(a.rate, 16_000);
        assert_eq!(a.channels, 1);
        assert_eq!(a.samples.len(), 4);
        assert!((a.samples[1] - 0.5).abs() < 0.01);
    }

    #[test]
    fn refuses_rubbish() {
        assert!(decode_wav(b"not a wav at all").is_err());
        assert!(decode_wav(&[]).is_err());
    }

    #[test]
    fn mixes_stereo_to_mono() {
        let bytes = wav16(&[16384, 0, 16384, 0], 16_000, 2);
        let a = decode_wav(&bytes).expect("decodes");
        let mono = to_mono_16k(&a);
        assert_eq!(mono.len(), 2);
        assert!((mono[0] - 0.25).abs() < 0.01);
    }

    #[test]
    fn resamples_eight_kilohertz() {
        let samples: Vec<i16> = (0..800).map(|i| if i % 2 == 0 { 8000 } else { -8000 }).collect();
        let a = decode_wav(&wav16(&samples, 8_000, 1)).expect("decodes");
        let mono = to_mono_16k(&a);
        assert!(mono.len() > 1500 && mono.len() < 1700, "got {}", mono.len());
    }
}
