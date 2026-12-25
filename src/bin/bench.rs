//! A quick measurement of how fast the engine actually runs on this machine.
//! Sixty seconds of synthetic audio, timed, so the number reported is a real
//! one rather than a hope.

use std::time::Instant;

use whisperglow::vad::{detect, Options, Weights, SAMPLE_RATE};

fn voiced(t: f32) -> f32 {
    let f0 = 120.0 + 25.0 * (2.0 * std::f32::consts::PI * 0.7 * t).sin();
    let mut v = 0.0;
    let mut h = 1.0;
    let mut amp = 0.5;
    while h * f0 < 7000.0 {
        v += amp * (2.0 * std::f32::consts::PI * h * f0 * t).sin();
        h += 1.0;
        amp *= 0.55;
    }
    v * 0.22
}

fn main() {
    let seconds = 60usize;
    let mut audio: Vec<f32> = Vec::with_capacity(seconds * SAMPLE_RATE);
    let mut seed = 12345u32;
    let mut noise = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    for i in 0..seconds * SAMPLE_RATE {
        let t = i as f32 / SAMPLE_RATE as f32;
        let phase = t % 4.0;
        let s = if phase < 2.0 {
            voiced(t) + 0.004 * noise()
        } else {
            0.004 * noise()
        };
        audio.push(s);
    }

    let started = Instant::now();
    let analysis = detect(&audio, Weights::default(), Options::new(), false);
    let elapsed = started.elapsed().as_secs_f64();

    let realtime = seconds as f64 / elapsed;
    println!("audio          {:.0} s", seconds as f64);
    println!("wall clock     {:.1} ms", elapsed * 1000.0);
    println!("real-time x    {:.0}x", realtime);
    println!("speech         {:.2} s in {} segments", analysis.speech_seconds, analysis.segments.len());
    println!("ratio          {:.3}", analysis.speech_ratio());
}
