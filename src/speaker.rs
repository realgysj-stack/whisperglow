//! Voices as points in space, which is how every serious speaker system works:
//! an embedding is a fixed-length vector for a stretch of speech that captures
//! how the voice sounds rather than what it said, and two stretches are the same
//! speaker when the vectors point the same way.
//!
//! The published systems use neural encoders for this. ECAPA-TDNN pools frame
//! statistics through attention and lands on a 192-dimensional embedding
//! (https://arxiv.org/html/2005.07143v3); x-vectors before it used the same
//! statistics-pooling idea on a time-delay network
//! (https://www.reson8.dev/wiki/diarization-explained). The pooling is the part
//! that matters here, and it does not need a network: the mean and spread of the
//! cepstra over the segment describe the vocal tract that produced them, which
//! is what distinguishes one speaker from another.
//!
//! Grouping embeddings into speakers follows pyannote's diarization pipeline:
//! agglomerative clustering with centroid linkage, merging the closest pair
//! until the closest pair is further apart than a threshold
//! (https://hal.science/hal-04247212/document).

use crate::features::CEPS;

/// Length of a fingerprint: mean and spread of every coefficient except the
/// first, which only carries loudness.
pub const DIM: usize = (CEPS - 1) * 2;

/// Pool a stretch of speech into one vector.
pub fn embed(frames: &[[f32; CEPS]]) -> Vec<f32> {
    let mut out = vec![0.0f32; DIM];
    if frames.is_empty() {
        return out;
    }
    let n = frames.len() as f32;
    for k in 1..CEPS {
        let mean = frames.iter().map(|f| f[k]).sum::<f32>() / n;
        let spread = (frames.iter().map(|f| (f[k] - mean) * (f[k] - mean)).sum::<f32>() / n).sqrt();
        out[k - 1] = mean;
        out[(CEPS - 1) + (k - 1)] = spread;
    }
    normalise(&mut out);
    out
}

fn normalise(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-9 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// How alike two fingerprints are: 1 is the same, 0 is unrelated.
pub fn similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0;
    let (mut na, mut nb) = (0.0f32, 0.0f32);
    for i in 0..a.len().min(b.len()) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let d = (na.sqrt() * nb.sqrt()).max(1e-9);
    (dot / d).clamp(-1.0, 1.0)
}

fn centroid(points: &[&Vec<f32>]) -> Vec<f32> {
    let mut c = vec![0.0f32; DIM];
    if points.is_empty() {
        return c;
    }
    for p in points {
        for (i, v) in p.iter().enumerate().take(DIM) {
            c[i] += v;
        }
    }
    for v in c.iter_mut() {
        *v /= points.len() as f32;
    }
    normalise(&mut c);
    c
}

/// Group fingerprints into speakers. Returns one label per input, numbered from
/// zero in the order the groups first appear.
pub fn cluster(embeddings: &[Vec<f32>], threshold: f32) -> Vec<usize> {
    let n = embeddings.len();
    if n == 0 {
        return Vec::new();
    }
    let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    loop {
        let mut best: Option<(usize, usize, f32)> = None;
        for i in 0..groups.len() {
            for j in (i + 1)..groups.len() {
                let a: Vec<&Vec<f32>> = groups[i].iter().map(|&k| &embeddings[k]).collect();
                let b: Vec<&Vec<f32>> = groups[j].iter().map(|&k| &embeddings[k]).collect();
                let d = 1.0 - similarity(&centroid(&a), &centroid(&b));
                if best.map(|(_, _, bd)| d < bd).unwrap_or(true) {
                    best = Some((i, j, d));
                }
            }
        }
        match best {
            // Merge while the closest pair is still closer than the threshold.
            Some((i, j, d)) if d <= threshold => {
                let moved = groups.remove(j);
                groups[i].extend(moved);
            }
            _ => break,
        }
    }
    let mut labels = vec![0usize; n];
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_by_key(|&g| groups[g].iter().copied().min().unwrap_or(usize::MAX));
    for (label, &g) in order.iter().enumerate() {
        for &k in &groups[g] {
            labels[k] = label;
        }
    }
    labels
}

/// Equal error rate: the point where wrongly accepting and wrongly rejecting
/// happen equally often, which is how speaker verification is scored
/// (https://arxiv.org/html/2005.07143v3). Given similarity scores for pairs that
/// really are the same speaker and for pairs that are not, this returns the rate
/// at which the two mistakes balance.
pub fn eer(genuine: &[f32], impostor: &[f32]) -> f32 {
    working_point(genuine, impostor).0
}

/// The similarity score where the two mistakes balance, which is the natural
/// place to put a yes-or-no threshold.
pub fn eer_threshold(genuine: &[f32], impostor: &[f32]) -> f32 {
    working_point(genuine, impostor).1
}

fn working_point(genuine: &[f32], impostor: &[f32]) -> (f32, f32) {
    if genuine.is_empty() || impostor.is_empty() {
        return (0.5, 0.5);
    }
    let mut best = (0.5f32, 0.5f32);
    let mut best_gap = f32::MAX;
    let mut thresholds: Vec<f32> = genuine.iter().chain(impostor.iter()).copied().collect();
    thresholds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    for t in thresholds {
        let missed = genuine.iter().filter(|s| **s < t).count() as f32 / genuine.len() as f32;
        let false_alarm = impostor.iter().filter(|s| **s >= t).count() as f32 / impostor.len() as f32;
        let gap = (missed - false_alarm).abs();
        if gap < best_gap {
            best_gap = gap;
            best = (0.5 * (missed + false_alarm), t);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::Front;
    use crate::vad::SAMPLE_RATE;

    fn tone(hz: f32, seconds: f32, gain: f32) -> Vec<f32> {
        let n = (SAMPLE_RATE as f32 * seconds) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                gain * (0.6 * (2.0 * std::f32::consts::PI * hz * t).sin()
                    + 0.3 * (2.0 * std::f32::consts::PI * hz * 2.0 * t).sin()
                    + 0.1 * (2.0 * std::f32::consts::PI * hz * 3.0 * t).sin())
            })
            .collect()
    }

    fn print(samples: &[f32]) -> Vec<f32> {
        embed(&Front::new().cepstra(samples))
    }

    #[test]
    fn the_same_voice_under_a_different_gain_matches() {
        let a = print(&tone(150.0, 1.0, 0.5));
        let b = print(&tone(150.0, 1.0, 0.05));
        assert!(similarity(&a, &b) > 0.99, "gain changed the fingerprint: {}", similarity(&a, &b));
    }

    #[test]
    fn different_voices_are_further_apart_than_one_voice_is_from_itself() {
        let a = print(&tone(150.0, 1.0, 0.5));
        let same = print(&tone(150.0, 0.7, 0.5));
        let other = print(&tone(330.0, 1.0, 0.5));
        let self_sim = similarity(&a, &same);
        let cross = similarity(&a, &other);
        assert!(self_sim > cross, "self {} was not above cross {}", self_sim, cross);
    }

    #[test]
    fn similarity_is_bounded_and_symmetric() {
        let a = print(&tone(200.0, 0.4, 0.5));
        let b = print(&tone(400.0, 0.4, 0.5));
        assert!((similarity(&a, &b) - similarity(&b, &a)).abs() < 1e-6);
        assert!((-1.0..=1.0).contains(&similarity(&a, &b)));
        assert!((similarity(&a, &a) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn two_separated_voices_split_into_two() {
        let a = print(&tone(140.0, 0.8, 0.5));
        let b = print(&tone(340.0, 0.8, 0.5));
        let labels = cluster(&[a.clone(), b.clone(), a, b], 0.1);
        assert_eq!(labels[0], labels[2]);
        assert_eq!(labels[1], labels[3]);
        assert_ne!(labels[0], labels[1]);
    }

    #[test]
    fn one_voice_stays_one_group() {
        let a = print(&tone(180.0, 0.8, 0.5));
        let b = print(&tone(180.0, 0.8, 0.4));
        let labels = cluster(&[a, b], 0.3);
        assert_eq!(labels[0], labels[1]);
    }

    #[test]
    fn equal_error_rate_reads_both_ends() {
        // Perfectly separable sets balance at zero.
        assert!(eer(&[0.9, 0.95, 0.85], &[0.1, 0.2, 0.15]) < 0.01);
        // Overlapping sets cannot do better than chance.
        assert!((eer(&[0.5, 0.5], &[0.5, 0.5]) - 0.5).abs() < 0.01);
        // Empty input has no answer, so it reports the uninformative one.
        assert_eq!(eer(&[], &[0.5]), 0.5);
    }

    #[test]
    fn the_balanced_point_sits_between_the_two_sets() {
        let t = eer_threshold(&[0.9, 0.95, 0.85], &[0.1, 0.2, 0.15]);
        assert!(t > 0.2 && t <= 0.85, "threshold landed at {}", t);
    }

    #[test]
    fn empty_speech_gives_an_empty_fingerprint() {
        let v = embed(&[]);
        assert_eq!(v.len(), DIM);
        assert!(v.iter().all(|x| *x == 0.0));
    }
}
