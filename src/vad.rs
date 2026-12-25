//! The detection engine: a small, deterministic voice detector built to run
//! faster than real time by a wide margin.
//!
//! Each 20 ms frame is turned into a handful of numbers that separate voice from
//! everything else: how loud it is against the room's own noise floor, how
//! spread out its spectrum is, where the energy sits, how quickly the spectrum
//! is changing, and how often the waveform crosses zero. A logistic model
//! combines them into one probability, and a state machine turns those
//! probabilities into speech that starts and stops without flickering.
//!
//! The weights are plain data. A model trained elsewhere can be dropped in
//! without touching the maths.

pub const SAMPLE_RATE: usize = 16_000;
pub const FRAME: usize = 320; // 20 ms
pub const HOP: usize = 160; // 10 ms
pub const FFT_N: usize = 512;

#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub bias: f32,
    pub energy: f32,
    pub flatness: f32,
    pub zcr: f32,
    pub band: f32,
    pub flux: f32,
    pub periodicity: f32,
}

impl Default for Weights {
    fn default() -> Self {
        // Tuned so silence and steady noise stay below the entry threshold while
        // voiced, harmonic sound clears it.
        Weights {
            bias: -1.2,
            energy: 2.4,
            flatness: -4.5,
            zcr: -1.2,
            band: 1.6,
            flux: 0.6,
            periodicity: 2.2,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// Probability needed to call a frame the start of speech.
    pub enter: f32,
    /// Probability below which speech is considered finished.
    pub exit: f32,
    /// How many frames in a row must clear `enter` before speech starts.
    pub onset_frames: usize,
    /// How many quiet frames end a segment, so pauses inside a sentence do not
    /// split it into pieces.
    pub hangover_frames: usize,
    /// Segments shorter than this are noise, not speech.
    pub min_seconds: f32,
}

impl Options {
    pub fn new() -> Self {
        Options { enter: 0.62, exit: 0.35, onset_frames: 2, hangover_frames: 18, min_seconds: 0.12 }
    }
}

#[derive(Clone, Debug)]
pub struct Segment {
    pub start: f32,
    pub end: f32,
    pub confidence: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Analysis {
    pub segments: Vec<Segment>,
    pub speech_seconds: f32,
    pub total_seconds: f32,
    /// Probability for every frame, when the caller asked for them.
    pub frame_prob: Vec<f32>,
}

impl Analysis {
    pub fn speech_ratio(&self) -> f32 {
        if self.total_seconds <= 0.0 {
            0.0
        } else {
            self.speech_seconds / self.total_seconds
        }
    }
}

/// In-place radix-2 Cooley-Tukey FFT. Written out rather than pulled in, so the
/// whole engine has no dependencies to fetch, audit or wait on at build time.
pub fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let angle = -2.0 * std::f32::consts::PI / len as f32;
        let (wr, wi) = (angle.cos(), angle.sin());
        let mut i = 0usize;
        while i < n {
            let (mut cr, mut ci) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let (ur, ui) = (re[i + k], im[i + k]);
                let (vr, vi) = (
                    re[i + k + len / 2] * cr - im[i + k + len / 2] * ci,
                    re[i + k + len / 2] * ci + im[i + k + len / 2] * cr,
                );
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr;
                im[i + k + len / 2] = ui - vi;
                let next = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = next;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Running detector. Frames are pushed one at a time, which is what lets a
/// Second-order Butterworth high pass at 90 Hz, so the bottom end of the world
/// is gone before anything is measured.
pub struct HighPass {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl HighPass {
    pub fn at(cutoff: f32, sample_rate: f32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * cutoff / sample_rate;
        let cos = w0.cos();
        let alpha = w0.sin() / (2.0 * 0.707_106_8);
        let a0 = 1.0 + alpha;
        HighPass {
            b0: (1.0 + cos) / 2.0 / a0,
            b1: -(1.0 + cos) / a0,
            b2: (1.0 + cos) / 2.0 / a0,
            a1: -2.0 * cos / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    pub fn step(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// caller stream audio through it as it arrives.
pub struct Detector {
    weights: Weights,
    options: Options,
    window: Vec<f32>,
    prev_mag: Vec<f32>,
    noise_db: f32,
    seeded: bool,
    frame: usize,
    probs: Vec<f32>,
    start_frame: usize,
    run: usize,
    quiet: usize,
    in_speech: bool,
    sum_conf: f32,
    segments: Vec<Segment>,
    keep_frames: bool,
    last: [f32; 6],
    hp: HighPass,
}

impl Detector {
    pub fn new(weights: Weights, options: Options) -> Self {
        let mut window = vec![0.0f32; FRAME];
        for (i, w) in window.iter_mut().enumerate() {
            // Hann window: keeps the ends of each frame from smearing the spectrum.
            *w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / FRAME as f32).cos();
        }
        Detector {
            weights,
            options,
            window,
            prev_mag: vec![0.0; FFT_N / 2],
            noise_db: -90.0,
            seeded: false,
            frame: 0,
            probs: Vec::new(),
            start_frame: 0,
            run: 0,
            quiet: 0,
            in_speech: false,
            sum_conf: 0.0,
            segments: Vec::new(),
            keep_frames: false,
            last: [0.0; 6],
            hp: HighPass::at(90.0, SAMPLE_RATE as f32),
        }
    }

    pub fn with_frame_probabilities(mut self, keep: bool) -> Self {
        self.keep_frames = keep;
        self
    }

    fn time_of(&self, frame: usize) -> f32 {
        (frame * HOP) as f32 / SAMPLE_RATE as f32
    }

    /// The measurements behind the most recent decision, in the order they enter
    /// the score: level, spectral flatness, zero-crossing rate, in-band ratio,
    /// spectral flux. Useful for tuning the weights against real recordings.
    pub fn last_features(&self) -> [f32; 6] {
        self.last
    }

    /// One frame of audio in, one probability out.
    pub fn push(&mut self, samples: &[f32]) -> f32 {
        let f = self.measure(samples);
        let (level, flatness, zcr, band_ratio, flux, periodicity) =
            (f[0], f[1], f[2], f[3], f[4], f[5]);
        let w = self.weights;
        let score = w.bias
            + w.energy * level
            + w.flatness * flatness
            + w.zcr * zcr
            + w.band * band_ratio
            + w.flux * flux.min(2.0)
            + w.periodicity * periodicity;
        let prob = 1.0 / (1.0 + (-score).exp());
        self.decide(prob)
    }

    /// Turns one frame into the five numbers the model reads. Kept apart from the
    /// decision so the state machine below stays readable.
    fn measure(&mut self, samples: &[f32]) -> [f32; 6] {
        let mut buf = [0.0f32; FFT_N];
        let mut im = [0.0f32; FFT_N];
        let n = samples.len().min(FRAME);
        // Everything below is measured after the high pass, so traffic rumble and
        // desk thumps cannot pose as a voice just by being loud.
        let mut clean = [0.0f32; FRAME];
        for i in 0..n {
            clean[i] = self.hp.step(samples[i]);
            buf[i] = clean[i] * self.window[i];
        }
        let mut energy = 0.0f64;
        for s in &clean[..n] {
            energy += (*s as f64) * (*s as f64);
        }
        let rms = (energy / n.max(1) as f64).sqrt() as f32;
        let db = 10.0 * (rms * rms + 1e-12).log10();

        // Zero crossings say a lot about whether a sound is voiced or noisy.
        let mut crossings = 0usize;
        for i in 1..n {
            if (clean[i - 1] >= 0.0) != (clean[i] >= 0.0) {
                crossings += 1;
            }
        }
        let zcr = crossings as f32 / n.max(1) as f32;

        // How strongly the frame repeats itself. Voiced sound lines up across a
        // pitch period; hiss and rumble do not, however loud they are.
        let mut periodicity = 0.0f32;
        let first = (SAMPLE_RATE / 400).max(2);
        let last = (SAMPLE_RATE / 80).min(n.saturating_sub(8));
        if energy > 1e-9 && last > first {
            let total: f32 = clean[..n].iter().map(|v| v * v).sum();
            for lag in first..=last {
                let mut dot = 0.0f32;
                let mut tail = 0.0f32;
                for i in 0..n - lag {
                    dot += clean[i] * clean[i + lag];
                    tail += clean[i + lag] * clean[i + lag];
                }
                let denom = (total * tail).sqrt();
                if denom > 1e-12 {
                    periodicity = periodicity.max(dot / denom);
                }
            }
        }
        let periodicity = periodicity.clamp(0.0, 1.0);

        fft(&mut buf, &mut im);
        let bins = FFT_N / 2;
        let mut mags = [0.0f32; FFT_N / 2];
        let mut total = 0.0f32;
        let mut band = 0.0f32;
        let mut log_sum = 0.0f64;
        for k in 1..bins {
            let m = (buf[k] * buf[k] + im[k] * im[k]).sqrt();
            mags[k] = m;
            total += m;
            let hz = k as f32 * SAMPLE_RATE as f32 / FFT_N as f32;
            if (200.0..=3400.0).contains(&hz) {
                band += m;
            }
            log_sum += (m as f64 + 1e-9).ln();
        }
        let mean_mag = total / (bins - 1) as f32;
        let geo = (log_sum / (bins - 1) as f64).exp() as f32;
        // Flatness near one means noise spread evenly; near zero means a tone or
        // a voice, which puts its energy in a few places.
        let flatness = if mean_mag > 1e-9 { (geo / mean_mag).min(1.0) } else { 0.0 };
        // Centred so a spectrum spread evenly over the whole range scores nothing.
        let band_ratio = if total > 1e-9 { band / total - 0.45 } else { -0.45 };
        let mut flux = 0.0f32;
        for k in 1..bins {
            let d = mags[k] - self.prev_mag[k];
            if d > 0.0 {
                flux += d;
            }
        }
        flux = if total > 1e-9 { flux / total } else { 0.0 };
        self.prev_mag.copy_from_slice(&mags);

        // The noise floor follows quiet quickly and loud slowly, so a room's hum
        // stops counting as sound without a passing voice dragging the floor up.
        if !self.seeded {
            self.noise_db = db;
            self.seeded = true;
        } else if db < self.noise_db {
            self.noise_db += (db - self.noise_db) * 0.08;
        } else {
            self.noise_db += (db - self.noise_db) * 0.0008;
        }
        let rel = (db - self.noise_db) / 20.0;
        // A floor seeded from the first frame cannot see sound that was already
        // there, so loudness is also judged against an absolute reference. The
        // louder reading wins, which keeps a quiet room quiet while a recording
        // that opens mid-sentence still registers.
        let absolute = (db + 55.0) / 20.0;
        let level = rel.max(absolute).clamp(-1.0, 4.0);
        let features = [level, flatness, zcr, band_ratio, flux.min(2.0), periodicity - 0.3];
        self.last = features;
        features
    }

    /// One probability in, one decision about where speech starts and stops out.
    fn decide(&mut self, prob: f32) -> f32 {
        if self.keep_frames {
            self.probs.push(prob);
        }

        let t = self.time_of(self.frame);
        if !self.in_speech {
            if prob >= self.options.enter {
                self.run += 1;
                if self.run >= self.options.onset_frames {
                    self.in_speech = true;
                    // Start where the run of speech began, not where it was confirmed.
                    self.start_frame = self.frame + 1 - self.run;
                    self.sum_conf = 0.0;
                    self.quiet = 0;
                }
            } else {
                self.run = 0;
            }
        } else {
            self.sum_conf += prob;
            if prob < self.options.exit {
                self.quiet += 1;
                if self.quiet >= self.options.hangover_frames {
                    let end = t - (self.quiet as f32 * HOP as f32 / SAMPLE_RATE as f32);
                    let start = self.time_of(self.start_frame);
                    let span = (self.frame - self.start_frame + 1).max(1) as f32;
                    if end - start >= self.options.min_seconds {
                        self.segments.push(Segment {
                            start,
                            end: end.max(start),
                            confidence: (self.sum_conf / span).clamp(0.0, 1.0),
                        });
                    }
                    self.in_speech = false;
                    self.run = 0;
                    self.quiet = 0;
                }
            } else {
                self.quiet = 0;
            }
        }
        self.frame += 1;
        prob
    }

    pub fn finish(mut self, total_seconds: f32) -> Analysis {
        if self.in_speech {
            let start = self.time_of(self.start_frame);
            let end = total_seconds.max(start);
            let span = (self.frame - self.start_frame + 1).max(1) as f32;
            if end - start >= self.options.min_seconds {
                self.segments.push(Segment {
                    start,
                    end,
                    confidence: (self.sum_conf / span).clamp(0.0, 1.0),
                });
            }
            self.in_speech = false;
        }
        let speech: f32 = self.segments.iter().map(|s| (s.end - s.start).max(0.0)).sum();
        Analysis {
            segments: self.segments,
            speech_seconds: speech,
            total_seconds,
            frame_prob: self.probs,
        }
    }
}

/// Runs the whole buffer through the detector, frame by frame with a 10 ms hop.
pub fn detect(samples: &[f32], weights: Weights, options: Options, keep_frames: bool) -> Analysis {
    let mut detector = Detector::new(weights, options).with_frame_probabilities(keep_frames);
    let total = samples.len() as f32 / SAMPLE_RATE as f32;
    if samples.len() >= FRAME {
        let mut i = 0usize;
        while i + FRAME <= samples.len() {
            detector.push(&samples[i..i + FRAME]);
            i += HOP;
        }
    }
    detector.finish(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((*seed >> 8) as f32 / 8_388_608.0) - 1.0
    }

    #[test]
    fn sine_lands_in_one_bin() {
        let mut re = vec![0.0f32; 64];
        let mut im = vec![0.0f32; 64];
        for i in 0..64 {
            re[i] = (2.0 * std::f32::consts::PI * 8.0 * i as f32 / 64.0).sin();
        }
        fft(&mut re, &mut im);
        let mags: Vec<f32> = (0..32).map(|k| (re[k] * re[k] + im[k] * im[k]).sqrt()).collect();
        let peak = mags.iter().cloned().fold(0.0f32, f32::max);
        assert!((mags[8] - peak).abs() < 1e-3, "peak at bin 8, got {:?}", peak);
    }

    #[test]
    fn silence_is_not_speech() {
        let samples = vec![0.0f32; SAMPLE_RATE];
        let a = detect(&samples, Weights::default(), Options::new(), false);
        assert!(a.segments.is_empty());
        assert_eq!(a.speech_seconds, 0.0);
    }

    #[test]
    fn steady_noise_is_not_speech() {
        let mut seed = 7u32;
        let samples: Vec<f32> = (0..SAMPLE_RATE * 2).map(|_| lcg(&mut seed) * 0.08).collect();
        let a = detect(&samples, Weights::default(), Options::new(), false);
        assert!(a.speech_ratio() < 0.2, "noise read as speech: {}", a.speech_ratio());
    }

    #[test]
    fn voiced_sound_is_found() {
        // A harmonic voice-like signal with syllable-rate amplitude changes,
        // over a quiet noise floor.
        let mut seed = 99u32;
        let mut samples = Vec::with_capacity(SAMPLE_RATE * 2);
        for i in 0..SAMPLE_RATE * 2 {
            let t = i as f32 / SAMPLE_RATE as f32;
            let env = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 3.0 * t).sin();
            let mut v = 0.0f32;
            for h in 1..=8 {
                v += (2.0 * std::f32::consts::PI * 120.0 * h as f32 * t).sin() / h as f32;
            }
            samples.push(0.25 * env * v + lcg(&mut seed) * 0.004);
        }
        let a = detect(&samples, Weights::default(), Options::new(), false);
        assert!(!a.segments.is_empty(), "no speech found in a voiced signal");
        assert!(a.speech_ratio() > 0.25, "too little speech: {}", a.speech_ratio());
    }

    #[test]
    fn streamed_frames_match_batch() {
        let mut seed = 5u32;
        let samples: Vec<f32> = (0..SAMPLE_RATE).map(|_| lcg(&mut seed) * 0.3).collect();
        let batch = detect(&samples, Weights::default(), Options::new(), false);
        let mut d = Detector::new(Weights::default(), Options::new());
        let mut i = 0;
        while i + FRAME <= samples.len() {
            d.push(&samples[i..i + FRAME]);
            i += HOP;
        }
        let streamed = d.finish(samples.len() as f32 / SAMPLE_RATE as f32);
        assert_eq!(batch.segments.len(), streamed.segments.len());
    }

    #[test]
    fn empty_audio_is_safe() {
        let a = detect(&[], Weights::default(), Options::new(), false);
        assert!(a.segments.is_empty());
        assert_eq!(a.speech_ratio(), 0.0);
    }

    #[test]
    fn sound_present_from_the_first_frame_is_found() {
        // A recording that opens mid-sentence has no leading silence for the
        // noise floor to learn from, and must still be detected.
        let mut seed = 11u32;
        let samples: Vec<f32> = (0..SAMPLE_RATE * 3 / 2)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let mut v = 0.0f32;
                let mut amp = 0.5;
                let mut h = 1.0;
                while h * 120.0 < 7000.0 {
                    v += amp * (2.0 * std::f32::consts::PI * h * 120.0 * t).sin();
                    h += 1.0;
                    amp *= 0.55;
                }
                v * 0.22 + lcg(&mut seed) * 0.003
            })
            .collect();
        let a = detect(&samples, Weights::default(), Options::new(), false);
        assert_eq!(a.segments.len(), 1, "expected one segment");
        assert!(a.speech_ratio() > 0.9, "found too little: {}", a.speech_ratio());
    }

    #[test]
    fn hiss_is_not_speech() {
        let mut seed = 3u32;
        let samples: Vec<f32> = (0..SAMPLE_RATE * 2).map(|_| lcg(&mut seed) * 0.08).collect();
        let a = detect(&samples, Weights::default(), Options::new(), false);
        assert!(a.segments.is_empty(), "hiss was taken for speech");
    }

    #[test]
    fn mains_hum_is_not_speech() {
        let samples: Vec<f32> = (0..SAMPLE_RATE * 2)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let w = 2.0 * std::f32::consts::PI * t;
                0.02 * (50.0 * w).sin() + 0.012 * (100.0 * w).sin() + 0.008 * (150.0 * w).sin()
            })
            .collect();
        let a = detect(&samples, Weights::default(), Options::new(), false);
        assert!(a.segments.is_empty(), "hum was taken for speech");
    }

    #[test]
    fn high_pass_removes_the_bottom_end() {
        let mut hp = HighPass::at(90.0, SAMPLE_RATE as f32);
        // A 20 Hz wave is far below the cutoff, so it should come out much quieter.
        let mut peak = 0.0f32;
        for i in 0..SAMPLE_RATE {
            let t = i as f32 / SAMPLE_RATE as f32;
            let y = hp.step((2.0 * std::f32::consts::PI * 20.0 * t).sin());
            if i > SAMPLE_RATE / 2 {
                peak = peak.max(y.abs());
            }
        }
        assert!(peak < 0.25, "20 Hz survived the filter at {}", peak);
    }
}
