//! Per-voice finishing touches measured against real reference recordings.
//!
//! The networks sing a slightly averaged voice. Three things were measured on the references and
//! put back here, voice by voice:
//!
//! 1. **Hiss between the overtones.** On smooth predicted mels the vocoder's harmonic/noise mix
//!    leans towards noise above 2 kHz, which is heard as a scratch on held vowels. `mix_bias`
//!    moves the mix logit back until the overtone-to-noise distance matches the reference.
//! 2. **Brightness.** `eq_db` returns the few dB of highs that go with that noise.
//! 3. **Sway.** `sway_cents` / `sway_hz` is the vibrato the reference singer uses on long notes
//!    (zero for the singers who hold them straight).
//!
//! The first two act only on frames that are clearly vowels (much more energy below 2 kHz than
//! above 4 kHz), so consonants and breaths keep their noise.

use crate::g2p::is_vowel_id;
use crate::nn::Rng;

/// Overtones the vocoder's carrier needs to cover the full band. Files that say fewer were
/// written with a low count and leave everything above a few kHz to the noise branch.
pub const FULL_BAND_HARMONICS: usize = 256;

const BIAS_HZ: [f32; 4] = [1500.0, 3000.0, 6000.0, 11000.0];
const MIDDLE_C_HZ: f32 = 261.63;
const EQ_HZ: [f32; 5] = [400.0, 1400.0, 3000.0, 6000.0, 11000.0];
/// Notes shorter than this are held straight by the reference singers.
const SWAY_MIN_NOTE_S: f32 = 0.45;

/// Finishing settings of one voice (or a blend of voices). `Default` changes nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VoiceFinish {
    /// Harmonic/noise mix offset (logit) at 3, 6 and 11 kHz; zero below 1.5 kHz.
    pub mix_bias: [f32; 3],
    /// Change of `mix_bias` per octave above middle C: singers get clearer as they go up and
    /// breathier as they go down, more than the networks predict.
    pub mix_tilt: [f32; 3],
    /// Brightness correction in dB at 0.4, 1.4, 3, 6 and 11 kHz.
    pub eq_db: [f32; 5],
    /// Vibrato depth on long notes, in cents.
    pub sway_cents: f32,
    /// Vibrato rate in Hz.
    pub sway_hz: f32,
}

/// Measured on 12 lines per voice and checked on 3 others. Index = voice id.
const VOICES: [VoiceFinish; 8] = [
    // laura
    VoiceFinish {
        mix_bias: [-0.13, 4.5, 4.26],
        mix_tilt: [0.0, 0.0, 0.0],
        eq_db: [0.0, 0.24, 1.02, 2.46, 1.62],
        sway_cents: 0.0,
        sway_hz: 0.0,
    },
    // owen
    VoiceFinish {
        mix_bias: [0.48, 4.79, 5.06],
        mix_tilt: [0.0, 0.0, 0.0],
        eq_db: [0.0, -0.03, 1.66, 4.18, 3.92],
        sway_cents: 0.0,
        sway_hz: 0.0,
    },
    // marcus
    VoiceFinish {
        mix_bias: [-0.32, 4.84, 4.82],
        mix_tilt: [0.0, 0.0, 0.0],
        eq_db: [0.0, 0.28, 1.35, 4.45, 3.19],
        sway_cents: 11.0,
        sway_hz: 5.3,
    },
    // nina
    VoiceFinish {
        mix_bias: [0.49, 4.85, 6.44],
        mix_tilt: [0.0, 0.0, 0.0],
        eq_db: [0.0, 0.06, 1.23, 4.11, 5.66],
        sway_cents: 0.0,
        sway_hz: 0.0,
    },
    // theo
    VoiceFinish {
        mix_bias: [-0.34, 5.38, 0.5],
        mix_tilt: [0.0, 0.0, 0.0],
        eq_db: [0.0, 0.14, 1.22, 1.51, 0.44],
        sway_cents: 12.0,
        sway_hz: 6.6,
    },
    // henry
    VoiceFinish {
        mix_bias: [0.54, 4.93, 7.0],
        mix_tilt: [0.0, 0.0, 0.0],
        eq_db: [0.0, 0.15, 1.66, 5.09, 5.88],
        sway_cents: 34.0,
        sway_hz: 5.4,
    },
    // ivy
    VoiceFinish {
        mix_bias: [0.53, 4.81, 5.82],
        mix_tilt: [0.0, 0.0, 0.0],
        eq_db: [0.0, 0.31, 1.49, 5.47, 5.13],
        sway_cents: 0.0,
        sway_hz: 0.0,
    },
    // grace
    VoiceFinish {
        mix_bias: [0.72, 4.49, 7.65],
        mix_tilt: [0.0, 0.0, 0.0],
        eq_db: [0.0, 0.53, 1.81, 3.67, 2.84],
        sway_cents: 30.0,
        sway_hz: 5.9,
    },
];

impl VoiceFinish {
    /// Finish of voice `singer_id`, or the weighted mix when `blend` names several voices.
    /// Voices without measurements count as "no change"; `None` when nothing would change.
    pub fn for_voice(singer_id: usize, blend: &[(usize, f32)]) -> Option<Self> {
        let total: f32 = blend.iter().map(|b| b.1.max(0.0)).sum();
        if blend.is_empty() || total <= 0.0 {
            return VOICES.get(singer_id).copied();
        }
        let mut out = Self::default();
        let mut rate_weight = 0.0f32;
        let mut known = false;
        for &(id, weight) in blend {
            let Some(v) = VOICES.get(id) else { continue };
            let w = weight.max(0.0) / total;
            known |= w > 0.0;
            for (o, x) in out.mix_bias.iter_mut().zip(v.mix_bias) {
                *o += w * x;
            }
            for (o, x) in out.mix_tilt.iter_mut().zip(v.mix_tilt) {
                *o += w * x;
            }
            for (o, x) in out.eq_db.iter_mut().zip(v.eq_db) {
                *o += w * x;
            }
            out.sway_cents += w * v.sway_cents;
            out.sway_hz += w * v.sway_cents * v.sway_hz;
            rate_weight += w * v.sway_cents;
        }
        out.sway_hz = if rate_weight > 0.0 { out.sway_hz / rate_weight } else { 0.0 };
        known.then_some(out)
    }

    /// Add the singer's vibrato to the vowels of a rendered contour. `score` gives the phoneme id
    /// and `frames` the length of each phoneme.
    pub fn sway(
        &self,
        f0_hz: &mut [f32],
        ph_ids: impl Iterator<Item = usize>,
        frames: &[usize],
        frame_s: f32,
        seed: u64,
    ) {
        if self.sway_cents <= 0.0 || self.sway_hz <= 0.0 {
            return;
        }
        let mut rng = Rng::new(seed ^ 0x51B7);
        let mut start = 0usize;
        for (ph_id, &n) in ph_ids.zip(frames) {
            let len_s = n as f32 * frame_s;
            if is_vowel_id(ph_id) && len_s > SWAY_MIN_NOTE_S {
                let grow = ((len_s - SWAY_MIN_NOTE_S) / 0.25).clamp(0.0, 1.0);
                // Rate and depth drift a little, as a singer's do.
                let (mut phase, mut d_rate, mut d_depth) = (0.0f32, 0.0f32, 0.0f32);
                for (l, hz) in f0_hz.iter_mut().skip(start).take(n).enumerate() {
                    let t = l as f32 * frame_s;
                    d_rate += -3.0 * frame_s * d_rate + 0.06 * rng.randn();
                    d_depth += -3.0 * frame_s * d_depth + 0.03 * rng.randn();
                    phase += std::f32::consts::TAU * frame_s * (self.sway_hz + d_rate.clamp(-0.6, 0.6));
                    let on = ((t - 0.12) / 0.25).clamp(0.0, 1.0);
                    let off = ((len_s - t) / 0.06).clamp(0.0, 1.0);
                    let depth = self.sway_cents * grow * on * on * (3.0 - 2.0 * on) * off;
                    if *hz > 0.0 {
                        let cents = depth * (1.0 + d_depth.clamp(-0.4, 0.4)) * phase.sin();
                        *hz *= (cents / 1200.0).exp2();
                    }
                }
            }
            start += n;
        }
    }
}

/// `VoiceFinish` spread over the bins of one vocoder.
pub(crate) struct FinishBins {
    mix: Vec<f32>,
    mix_tilt: Vec<f32>,
    log_gain: Vec<f32>,
    bin_hz: f32,
}

impl FinishBins {
    pub(crate) fn new(finish: &VoiceFinish, n_bins: usize, bin_hz: f32) -> Self {
        let at = |k: usize| k as f32 * bin_hz;
        let mix_curve = |[a, b, c]: [f32; 3]| -> Vec<f32> {
            (0..n_bins).map(|k| interp(&BIAS_HZ, &[0.0, a, b, c], at(k))).collect()
        };
        Self {
            mix: mix_curve(finish.mix_bias),
            mix_tilt: mix_curve(finish.mix_tilt),
            // dB of amplitude to natural log.
            log_gain: (0..n_bins)
                .map(|k| interp(&EQ_HZ, &finish.eq_db, at(k)) * std::f32::consts::LN_10 / 20.0)
                .collect(),
            bin_hz,
        }
    }

    /// Adjust one voiced frame of the vocoder head, sung at `f0_hz`, in place.
    pub(crate) fn apply(&self, f0_hz: f32, log_mag: &mut [f32], mix_logit: &mut [f32]) {
        let level_db = |lo: f32, hi: f32| {
            let n = log_mag.len();
            let (a, b) = ((lo / self.bin_hz) as usize, (hi / self.bin_hz) as usize);
            let e: f32 = log_mag[a.min(n)..b.min(n)]
                .iter()
                .map(|v| (2.0 * v.clamp(-11.5, 5.0)).exp())
                .sum();
            10.0 * (e + 1e-12).log10()
        };
        // 0 on hissy frames (voiced consonants), 1 on clear vowels.
        let gap = level_db(80.0, 2000.0) - level_db(4000.0, 12000.0);
        let w = ((gap - 4.0) / 8.0).clamp(0.0, 1.0);
        if w <= 0.0 {
            return;
        }
        for (v, g) in log_mag.iter_mut().zip(&self.log_gain) {
            *v += w * g;
        }
        // One octave either way is as far as the measurements reach.
        let octaves = (f0_hz / MIDDLE_C_HZ).log2().clamp(-1.0, 1.0);
        for ((v, b), t) in mix_logit.iter_mut().zip(&self.mix).zip(&self.mix_tilt) {
            *v += w * (b + octaves * t);
        }
    }
}

/// Piecewise-linear curve through `(xs, ys)`, flat outside.
fn interp(xs: &[f32], ys: &[f32], x: f32) -> f32 {
    let Some(i) = xs.iter().position(|&v| x < v) else {
        return ys[ys.len() - 1];
    };
    if i == 0 {
        return ys[0];
    }
    ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_voice_changes_nothing_and_blends_are_weighted() {
        assert_eq!(VoiceFinish::for_voice(20, &[]), None);
        assert_eq!(VoiceFinish::for_voice(0, &[(20, 1.0)]), None);
        assert_eq!(VoiceFinish::for_voice(3, &[(5, 2.0)]), VoiceFinish::for_voice(5, &[]));
        let (a, b) = (VOICES[0], VOICES[5]);
        let mix = VoiceFinish::for_voice(0, &[(0, 1.0), (5, 3.0)]).unwrap();
        assert!((mix.mix_bias[2] - (0.25 * a.mix_bias[2] + 0.75 * b.mix_bias[2])).abs() < 1e-5);
        assert!((mix.sway_cents - (0.25 * a.sway_cents + 0.75 * b.sway_cents)).abs() < 1e-4);
        assert!((mix.sway_hz - b.sway_hz).abs() < 0.5);
    }

    #[test]
    fn vowels_are_cleaned_and_hiss_is_left_alone() {
        let n = 513;
        let bin_hz = 48_000.0 / 1024.0;
        let bins = FinishBins::new(&VOICES[5], n, bin_hz);
        let vowel: Vec<f32> = (0..n).map(|k| if k < 40 { 1.0 } else { -5.0 }).collect();
        let hiss: Vec<f32> = (0..n).map(|k| if k < 40 { -5.0 } else { 0.0 }).collect();
        let k6 = (6000.0 / bin_hz) as usize;

        let (mut mag, mut mix) = (vowel.clone(), vec![0.0; n]);
        bins.apply(MIDDLE_C_HZ, &mut mag, &mut mix);
        assert_eq!(mix[10], 0.0, "nothing changes below 1.5 kHz");
        assert!((mix[k6] - VOICES[5].mix_bias[1]).abs() < 0.1);
        assert!(mag[k6] > vowel[k6]);

        let (mut mag, mut mix) = (hiss.clone(), vec![0.0; n]);
        bins.apply(MIDDLE_C_HZ, &mut mag, &mut mix);
        assert_eq!(mag, hiss);
        assert!(mix.iter().all(|&m| m == 0.0));
    }

    #[test]
    fn sway_moves_long_vowels_only() {
        let finish = VOICES[5];
        let vowel = crate::g2p::phoneme_to_id("ow").unwrap();
        let m = crate::g2p::phoneme_to_id("m").unwrap();
        let frames = [60usize, 200, 200];
        let mut f0 = vec![200.0f32; 460];
        finish.sway(&mut f0, [vowel, m, vowel].into_iter(), &frames, 0.005, 1);
        assert!(f0[..260].iter().all(|&v| v == 200.0), "short vowel and consonant stay put");
        let cents = |v: f32| 1200.0 * (v / 200.0).log2();
        let peak = f0[260..].iter().map(|&v| cents(v).abs()).fold(0.0, f32::max);
        assert!(peak > 0.6 * finish.sway_cents && peak < 1.45 * finish.sway_cents, "{peak}");
    }
}
