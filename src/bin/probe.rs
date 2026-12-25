//! Temporary: print the frame measurements for a set of synthetic signals so the
//! weights can be tuned against numbers rather than guesses.

use whisperglow::vad::{Detector, Options, Weights, FRAME, HOP, SAMPLE_RATE};

fn report(name: &str, samples: &[f32]) {
    let mut d = Detector::new(Weights::default(), Options::new()).with_frame_probabilities(true);
    let mut sums = [0.0f32; 6];
    let mut probs = 0.0f32;
    let mut frames = 0usize;
    let mut i = 0usize;
    while i + FRAME <= samples.len() {
        let p = d.push(&samples[i..i + FRAME]);
        let f = d.last_features();
        for k in 0..6 {
            sums[k] += f[k];
        }
        probs += p;
        frames += 1;
        i += HOP;
    }
    let a = d.finish(samples.len() as f32 / SAMPLE_RATE as f32);
    let mean: Vec<String> = sums.iter().map(|v| format!("{:+.2}", v / frames as f32)).collect();
    println!(
        "{:<20} level {} flat {} zcr {} band {} flux {} per {}  | prob {:.3} segs {}",
        name,
        mean[0],
        mean[1],
        mean[2],
        mean[3],
        mean[4],
        mean[5],
        probs / frames as f32,
        a.segments.len()
    );
    if !a.segments.is_empty() {
        let spans: Vec<String> = a
            .segments
            .iter()
            .map(|g| format!("{:.2}-{:.2}", g.start, g.end))
            .collect();
        println!("{:<20}   segments: {}", "", spans.join(" "));
    }
}

fn main() {
    let secs = 3.0f32;
    let n = (SAMPLE_RATE as f32 * secs) as usize;
    let mut seed = 7u32;
    let mut noise = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let harmonic = |t: f32, fade: f32| {
        let mut v = 0.0;
        let mut amp = 0.5;
        let mut h = 1.0;
        while h * 120.0 < 7000.0 {
            v += amp * (2.0 * std::f32::consts::PI * h * 120.0 * t).sin();
            h += 1.0;
            amp *= fade;
        }
        v * 0.22
    };

    report(
        "harmonics 0.55",
        &(0..n).map(|i| harmonic(i as f32 / SAMPLE_RATE as f32, 0.55) + 0.003 * noise()).collect::<Vec<_>>(),
    );

    report(
        "harmonics 1/h",
        &(0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let mut v = 0.0;
                for h in 1..20 {
                    v += 0.15 / h as f32 * (2.0 * std::f32::consts::PI * 120.0 * h as f32 * t).sin();
                }
                v + 0.003 * noise()
            })
            .collect::<Vec<_>>(),
    );

    report(
        "formant vowel",
        &(0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let mut v = 0.0;
                for h in 1..30 {
                    let f = h as f32 * 130.0;
                    let f1 = (-((f - 700.0) / 130.0).powi(2)).exp();
                    let f2 = (-((f - 1200.0) / 160.0).powi(2)).exp();
                    let f3 = (-((f - 2600.0) / 200.0).powi(2)).exp();
                    let amp = 0.05 + 0.4 * (f1 + 0.7 * f2 + 0.3 * f3);
                    v += amp * (2.0 * std::f32::consts::PI * f * t).sin();
                }
                v * 0.35 + 0.003 * noise()
            })
            .collect::<Vec<_>>(),
    );

    report(
        "vowel + room noise",
        &(0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let mut v = 0.0;
                for h in 1..30 {
                    let f = h as f32 * 130.0;
                    let f1 = (-((f - 700.0) / 130.0).powi(2)).exp();
                    let f2 = (-((f - 1200.0) / 160.0).powi(2)).exp();
                    let amp = 0.05 + 0.4 * (f1 + 0.7 * f2);
                    v += amp * (2.0 * std::f32::consts::PI * f * t).sin();
                }
                v * 0.12 + 0.02 * noise()
            })
            .collect::<Vec<_>>(),
    );

    report("white noise loud", &(0..n).map(|_| 0.08 * noise()).collect::<Vec<_>>());
    report("white noise quiet", &(0..n).map(|_| 0.01 * noise()).collect::<Vec<_>>());
    report("hiss at -30 dB", &(0..n).map(|_| 0.03 * noise()).collect::<Vec<_>>());

    // Mains hum plus its harmonics: tonal, loud, and definitely not a voice.
    report(
        "50 Hz hum",
        &(0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let tau = 2.0 * std::f32::consts::PI * t;
                0.02 * (50.0 * tau).sin() + 0.012 * (100.0 * tau).sin() + 0.008 * (150.0 * tau).sin()
            })
            .collect::<Vec<_>>(),
    );

    // Traffic and air handling: energy low down, nothing above it.
    report(
        "low rumble",
        &{
            let mut y1 = 0.0f32;
            let mut y2 = 0.0f32;
            (0..n)
                .map(|_| {
                    y1 = 0.98 * y1 + 0.02 * noise();
                    y2 = 0.98 * y2 + 0.02 * noise();
                    y1 * 1.6
                })
                .collect::<Vec<_>>()
        },
    );

    report(
        "speech in hiss",
        &(0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                harmonic(t, 0.55) + 0.03 * noise()
            })
            .collect::<Vec<_>>(),
    );

    // Speech-like: 300 ms voiced bursts with gaps, the shape real speech has.
    report(
        "bursts",
        &(0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let on = (t % 0.6) < 0.3;
                if on {
                    harmonic(t, 0.55) + 0.003 * noise()
                } else {
                    0.003 * noise()
                }
            })
            .collect::<Vec<_>>(),
    );
}
