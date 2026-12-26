//! Measures the voice work against real recordings rather than synthetic tones.
//!
//! Usage: cargo run --release --bin voice -- /path/to/*.wav
//!
//! Reports, for the files given:
//!   - whether one recording is read as one speaker
//!   - speaker similarity for split halves of one recording against pairs of
//!     different recordings, and the equal error rate those two sets give
//!   - whether two different recordings spliced together are read as two speakers
//!   - pitch per recording, and how much the fingerprint moves when the same
//!     recording is made quieter
//!   - how long the whole thing took per second of audio

use std::time::Instant;
use whisperglow::profile::{self, SAME_SPEAKER};
use whisperglow::speaker;
use whisperglow::vad::SAMPLE_RATE;
use whisperglow::wav;

fn read(path: &str) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    let audio = wav::decode_wav(&bytes).ok()?;
    Some(wav::to_mono_16k(&audio))
}

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("give me some wav files");
        return;
    }
    let mut clips: Vec<(String, Vec<f32>)> = Vec::new();
    for p in &paths {
        match read(p) {
            Some(s) if s.len() > SAMPLE_RATE / 2 => clips.push((p.clone(), s)),
            _ => eprintln!("skipped {p}"),
        }
    }
    if clips.len() < 2 {
        eprintln!("need at least two recordings");
        return;
    }

    let started = Instant::now();
    let mut audio_seconds = 0.0f64;
    let mut prints: Vec<Vec<f32>> = Vec::new();
    let mut halves: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    let mut quiet_match: Vec<f32> = Vec::new();

    println!("{:<14} {:>6} {:>8} {:>6} {:>7} {:>6}", "clip", "secs", "speakers", "pitch", "snr_db", "segs");
    for (name, samples) in &clips {
        audio_seconds += samples.len() as f64 / SAMPLE_RATE as f64;
        let v = profile::listen(samples, SAME_SPEAKER);
        let label = name.rsplit('/').next().unwrap_or(name);
        println!(
            "{:<14} {:>6.1} {:>8} {:>6.0} {:>7.1} {:>6}",
            label.trim_end_matches(".wav"),
            samples.len() as f64 / SAMPLE_RATE as f64,
            v.speakers,
            v.pitch_hz,
            v.snr_db,
            v.segments.len()
        );
        // Halves of one recording are the same voice; they stand in for a second
        // recording of the same person, which this corpus does not give us.
        let mid = samples.len() / 2;
        let a = speaker::embed(&whisperglow::features::Front::new().cepstra(&samples[..mid]));
        let b = speaker::embed(&whisperglow::features::Front::new().cepstra(&samples[mid..]));
        halves.push((a, b));
        // Same recording, made 20 dB quieter.
        let quieter: Vec<f32> = samples.iter().map(|x| x * 0.1).collect();
        let q = profile::listen(&quieter, SAME_SPEAKER);
        quiet_match.push(speaker::similarity(&v.fingerprint, &q.fingerprint));
        prints.push(v.fingerprint);
    }

    // One recording against itself in two pieces: genuine pairs.
    let genuine: Vec<f32> = halves.iter().map(|(a, b)| speaker::similarity(a, b)).collect();
    // Every pair of different recordings: impostor pairs.
    let mut impostor: Vec<f32> = Vec::new();
    for i in 0..prints.len() {
        for j in (i + 1)..prints.len() {
            impostor.push(speaker::similarity(&prints[i], &prints[j]));
        }
    }
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    let min = |v: &[f32]| v.iter().cloned().fold(f32::MAX, f32::min);
    let max = |v: &[f32]| v.iter().cloned().fold(f32::MIN, f32::max);
    let err = speaker::eer(&genuine, &impostor);
    println!();
    println!("same speaker (halves of one clip): mean {:.3}  range {:.3}..{:.3}  n={}", mean(&genuine), min(&genuine), max(&genuine), genuine.len());
    println!("different speakers (clip pairs)  : mean {:.3}  range {:.3}..{:.3}  n={}", mean(&impostor), min(&impostor), max(&impostor), impostor.len());
    println!("equal error rate on those sets    : {:.3}", err);
    println!("similarity where they balance     : {:.3}", speaker::eer_threshold(&genuine, &impostor));
    println!("fingerprint kept at 20 dB quieter : mean {:.3}  worst {:.3}", mean(&quiet_match), min(&quiet_match));

    // Two different voices spliced into one recording should come back as two.
    let mut spliced_ok = 0;
    let mut spliced = 0;
    for i in 0..clips.len() - 1 {
        let mut joined = clips[i].1.clone();
        joined.extend(std::iter::repeat_n(0.0f32, (SAMPLE_RATE as f32 * 0.6) as usize));
        joined.extend(clips[i + 1].1.clone());
        let v = profile::listen(&joined, SAME_SPEAKER);
        spliced += 1;
        if v.speakers == 2 {
            spliced_ok += 1;
        }
    }
    println!("two voices spliced, read as two  : {}/{}", spliced_ok, spliced);

    // Threshold sweep: how a given distance splits single voices (wrongly) against
    // how it separates two voices spliced together (rightly).
    if std::env::args().any(|a| a == "--sweep") {
        println!();
        println!("{:>7} {:>14} {:>16}", "cut", "one voice kept", "two voices split");
        let mut cut = 0.01f32;
        while cut <= 0.1301 {
            let mut kept = 0;
            for (_, samples) in &clips {
                if profile::listen(samples, cut).speakers == 1 {
                    kept += 1;
                }
            }
            let mut split = 0;
            for i in 0..clips.len() - 1 {
                let mut joined = clips[i].1.clone();
                joined.extend(std::iter::repeat_n(0.0f32, (SAMPLE_RATE as f32 * 0.6) as usize));
                joined.extend(clips[i + 1].1.clone());
                if profile::listen(&joined, cut).speakers >= 2 {
                    split += 1;
                }
            }
            println!("{:>7.3} {:>10}/{:<3} {:>12}/{:<3}", cut, kept, clips.len(), split, clips.len() - 1);
            cut += 0.01;
        }
    }

    let elapsed = started.elapsed().as_secs_f64();
    println!("time: {:.2}s of work for {:.1}s of audio, {:.1}x real time", elapsed, audio_seconds, audio_seconds / elapsed.max(1e-9));
}
