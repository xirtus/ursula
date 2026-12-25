//! Zero-dependency OpenSing-compatible `verify` + Phase 0 quality metrics
//! using a zero-alloc real-packed 4096-pt Wiener-Khinchin `MPM-FFT` pitch tracker.

use std::borrow::Cow;
use std::f64::consts::TAU;
use std::fmt::Write as _;
use std::path::Path;

use crate::json::{self, Value as JsonValue};

/// Standard OpenSing preroll before beat 0 (seconds).
pub const PREROLL_SEC: f64 = 1.0;

/// Default bass-safe singing pitch floor (Hz, below C2 = 65.4 Hz).
pub const DEFAULT_FMIN_HZ: f64 = 60.0;
/// Default singing pitch ceiling (Hz, above C6 = 1046.5 Hz).
pub const DEFAULT_FMAX_HZ: f64 = 1200.0;
/// Default per-note pitch error tolerance (cents).
pub const DEFAULT_PITCH_TOL_CENTS: f64 = 45.0;

const SILENT_DBFS_THRESHOLD: f64 = -48.0;
const CLIPPING_RISK_DBFS: f64 = -0.3;
const CLIPPING_SAMPLE_ABS: f32 = 0.999;
const PCM_CLIPPING_SAMPLE_ABS: f32 = 0.9999;
const MPM_CUTOFF_K: f64 = 0.93;
const MPM_MIN_CONFIDENCE: f64 = 0.35;
const MIN_ENERGY_FLOOR: f64 = 1e-7;
const MIN_SEGMENT_SAMPLES: usize = 256;
const DEFAULT_W_MAX: usize = 1536;
const QUALITY_MAX_FRAMES: usize = 120;

/// Input note metadata for closed-loop singing verification.
#[derive(Debug, Clone)]
pub struct VerifyNote {
    pub bar: i64,
    pub beat: f64,
    /// Quarter-note beat offset from beat 0.
    pub start_beat: f64,
    /// Note duration in quarter-note beats.
    pub duration_beats: f64,
    /// Written MIDI pitch (before derived-track `transpose`).
    pub midi: i32,
    /// Written pitch name (e.g. `"A4"`).
    pub pitch_name: String,
    pub lyric: String,
    /// Optional vowel core span `(start_sec, end_sec)` including `preroll_sec`
    /// (but excluding derived-track `delay_ms`, which is added automatically).
    pub vowel_span_sec: Option<(f64, f64)>,
}

/// Configuration for `verify_audio` / `verify_wav_file`.
#[derive(Debug, Clone)]
pub struct VerifyConfig {
    pub track_name: String,
    pub bpm: f64,
    pub preroll_sec: f64,
    pub pitch_tol_cents: f64,
    pub fmin_hz: f64,
    pub fmax_hz: f64,
    /// Optional voicebank range `(min_midi, max_midi)`.
    pub voice_range_midi: Option<(i32, i32)>,
    /// Derived-track transposition in semitones.
    pub transpose: i32,
    /// Derived-track detune offset in cents.
    pub detune_cents: f64,
    /// Derived-track delay in milliseconds (prepended silence on rendered stem).
    pub delay_ms: f64,
    /// Compute extended Phase 0 objective quality metrics (`--quality`).
    pub quality: bool,
    /// Optional mono reference buffer (same sample rate) for `zcr_ratio_vs_ref`.
    pub ref_mono: Option<Vec<f32>>,
    /// Optional synthesis metadata echoed into JSON output.
    pub refine_steps: Option<u32>,
    pub refine_sigma: Option<f64>,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            track_name: "lead".to_string(),
            bpm: 120.0,
            preroll_sec: PREROLL_SEC,
            pitch_tol_cents: DEFAULT_PITCH_TOL_CENTS,
            fmin_hz: DEFAULT_FMIN_HZ,
            fmax_hz: DEFAULT_FMAX_HZ,
            voice_range_midi: None,
            transpose: 0,
            detune_cents: 0.0,
            delay_ms: 0.0,
            quality: false,
            ref_mono: None,
            refine_steps: None,
            refine_sigma: None,
        }
    }
}

/// Global or per-note QA issue entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyIssue {
    pub note_index: Option<usize>,
    pub bar: Option<i64>,
    pub lyric: Option<String>,
    pub code: String,
}

/// Per-note verification result.
#[derive(Debug, Clone, PartialEq)]
pub struct NoteReport {
    pub index: usize,
    pub bar: i64,
    pub beat: f64,
    pub lyric: String,
    pub target_pitch: String,
    pub measured_f0_hz: Option<f64>,
    pub cents_error: Option<f64>,
    /// Interquartile spread of voiced pitch samples across the vowel core (cents).
    pub f0_iqr_cents: Option<f64>,
    pub rms_dbfs: f64,
    pub issues: Vec<String>,
}

/// 7-band energy distribution relative to total signal energy (dB).
#[derive(Debug, Clone, PartialEq)]
pub struct BandEnergyDb {
    pub lt_200_hz: f64,
    pub b_200_1k_hz: f64,
    pub b_1k_3k_hz: f64,
    pub b_3k_6k_hz: f64,
    pub b_6k_10k_hz: f64,
    pub b_10k_16k_hz: f64,
    pub gt_16k_hz: f64,
}

/// Phase 0 objective vocal quality metrics (`--quality`).
/// HNR fields use a Boersma window-corrected autocorrelation harmonicity proxy.
#[derive(Debug, Clone, PartialEq)]
pub struct QualityMetrics {
    pub peak_dbfs: f64,
    pub rms_dbfs: f64,
    pub crest_db: f64,
    pub clipping_samples: usize,
    pub zcr_hz: f64,
    pub zcr_ratio_vs_ref: Option<f64>,
    /// Autocorrelation/harmonicity proxy across voiced frames (dB).
    pub hnr_voiced_db: Option<f64>,
    /// Autocorrelation/harmonicity proxy in the 6–10 kHz band at voiced F0 lag (dB).
    pub hnr_6_10k_db: Option<f64>,
    pub hnr_method: &'static str,
    pub spectral_tilt_db_per_oct: f64,
    /// Native ECHOGRAM Channel-1 (`E_ih`) inter-harmonic void spectral flatness (`0..1`).
    pub e_ih_flatness: Option<f64>,
    /// Native ECHOGRAM Channel-1 (`E_ih`) inter-harmonic void spectral tilt (`dB/oct`, `1–12 kHz`).
    pub e_ih_tilt_db_per_oct: Option<f64>,
    /// Native ECHOGRAM `E_ih` classification: `"CLEAN"`, `"VACUUM_VOID"`, `"WHITE_HISS_OVERSHOOT"`, or `"UNVOICED"`.
    pub e_ih_status: &'static str,
    pub bands_db: BandEnergyDb,
}

/// Compact in-RAM PCM acoustic quality metrics returned by [`verify_pcm_metrics`]
/// and serialized by [`verify_pcm_to_json`] / `ursula_verify_pcm_json`.
#[derive(Debug, Clone, PartialEq)]
pub struct PcmVerifyMetrics {
    pub sample_rate: u32,
    pub channels: u32,
    pub duration_sec: f64,
    pub peak_linear: f64,
    pub peak_dbfs: f64,
    pub rms_dbfs: f64,
    pub clipped_samples: usize,
    pub median_f0_hz: f64,
    pub echogram_e_ih_db: f64,
    pub echogram_void_score: f64,
    pub echogram_status: &'static str,
    pub e_ih_flatness: Option<f64>,
    pub e_ih_tilt_db_per_oct: Option<f64>,
}

/// Full verification report matching OpenSing `verify --json` (+ optional Phase 0 `quality`).
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyReport {
    pub ok: bool,
    pub track: String,
    pub sample_rate: u32,
    pub duration_sec: f64,
    pub peak_dbfs: f64,
    pub rms_dbfs: f64,
    pub notes_checked: usize,
    pub mean_abs_pitch_error_cents: Option<f64>,
    pub issue_count: usize,
    pub issues: Vec<VerifyIssue>,
    pub notes: Vec<NoteReport>,
    pub quality: Option<QualityMetrics>,
    pub refine_steps: Option<u32>,
    pub refine_sigma: Option<f64>,
}

/// Self-contained radix-2 Cooley-Tukey complex FFT plan.
struct FftPlan {
    n: usize,
    bit_rev: Vec<usize>,
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two() && n >= 2);
        let mut bit_rev = vec![0usize; n];
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            bit_rev[i] = j;
        }
        let mut tw_re = Vec::with_capacity(n - 1);
        let mut tw_im = Vec::with_capacity(n - 1);
        let mut half = 1usize;
        while half < n {
            let len = half << 1;
            let step = -TAU / len as f64;
            for k in 0..half {
                let ang = step * k as f64;
                tw_re.push(ang.cos() as f32);
                tw_im.push(ang.sin() as f32);
            }
            half = len;
        }
        Self {
            n,
            bit_rev,
            tw_re,
            tw_im,
        }
    }

    fn exec(&self, re: &mut [f32], im: &mut [f32], inv: bool) {
        let n = self.n;
        for i in 0..n {
            let j = self.bit_rev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inv { -1.0f32 } else { 1.0f32 };
        let mut off = 0usize;
        let mut half = 1usize;
        while half < n {
            let len = half << 1;
            let tr = &self.tw_re[off..off + half];
            let ti = &self.tw_im[off..off + half];
            let mut start = 0usize;
            while start < n {
                for k in 0..half {
                    let wr = tr[k];
                    let wi = ti[k] * sign;
                    let i0 = start + k;
                    let i1 = i0 + half;
                    let vr = re[i1] * wr - im[i1] * wi;
                    let vi = re[i1] * wi + im[i1] * wr;
                    re[i1] = re[i0] - vr;
                    im[i1] = im[i0] - vi;
                    re[i0] += vr;
                    im[i0] += vi;
                }
                start += len;
            }
            off += half;
            half = len;
        }
        if inv {
            let inv_n = 1.0f32 / n as f32;
            for i in 0..n {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }
}

#[inline]
fn parabolic_interp(y0: f64, y1: f64, y2: f64) -> f64 {
    let denom = y0 - 2.0 * y1 + y2;
    if denom.abs() < 1e-18 {
        0.0
    } else {
        (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
    }
}

#[inline]
fn hz_to_midi(hz: f64) -> f64 {
    if hz <= 0.0 || !hz.is_finite() {
        0.0
    } else {
        69.0 + 12.0 * (hz / 440.0).log2()
    }
}

#[inline]
fn round_to(v: f64, decimals: i32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let scale = 10.0f64.powi(decimals);
    let r = (v * scale).round() / scale;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

/// Convert a MIDI note number to scientific pitch notation (e.g. `69 -> "A4"`).
pub fn midi_to_note_name(midi: i32) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let pc = midi.rem_euclid(12) as usize;
    let octave = midi.div_euclid(12) - 1;
    format!("{}{}", NAMES[pc], octave)
}

/// Zero-allocation real-packed Wiener-Khinchin `MPM-FFT` singing pitch estimator.
/// At 44.1/48 kHz with `fmin = 60.0 Hz`, allocates a single `4096`-pt FFT plan and scratch buffers.
pub struct PitchEstimator {
    plan: FftPlan,
    z_re: Vec<f32>,
    z_im: Vec<f32>,
    c_re: Vec<f32>,
    c_im: Vec<f32>,
    pref: Vec<f64>,
    curve: Vec<f64>,
    peaks: Vec<(usize, f64)>,
    w_max: usize,
    tau_max: usize,
}

impl PitchEstimator {
    /// Preallocate FFT plan and scratch buffers for `(sample_rate, fmin_hz)`.
    pub fn new(sample_rate: u32, fmin_hz: f64) -> Self {
        let sr = sample_rate.max(1) as f64;
        let fmin = if fmin_hz.is_finite() && fmin_hz > 1.0 {
            fmin_hz
        } else {
            DEFAULT_FMIN_HZ
        };
        let tau_max = (sr / fmin).ceil() as usize;
        // Scale correlation window proportionally for sample rates above 48 kHz while keeping
        // 48 kHz / 44.1 kHz at w_max=1536 (len_b=2338 <= 4096).
        let w_max = if sample_rate > 48_000 {
            ((DEFAULT_W_MAX as f64) * (sr / 48_000.0)).round() as usize
        } else {
            DEFAULT_W_MAX
        };
        let len_b = w_max.saturating_add(tau_max).saturating_add(2);
        let nfft = len_b.max(512).next_power_of_two();
        Self {
            plan: FftPlan::new(nfft),
            z_re: vec![0.0; nfft],
            z_im: vec![0.0; nfft],
            c_re: vec![0.0; nfft],
            c_im: vec![0.0; nfft],
            pref: vec![0.0; len_b + 1],
            curve: vec![0.0; tau_max + 3],
            peaks: Vec::with_capacity(32),
            w_max,
            tau_max,
        }
    }

    /// Estimate F0 (Hz) on a single segment using real-packed Wiener-Khinchin `MPM-FFT`.
    /// Zero heap allocations after construction.
    pub fn estimate_mpm(
        &mut self,
        seg: &[f32],
        sample_rate: u32,
        fmin_hz: f64,
        fmax_hz: f64,
    ) -> Option<f64> {
        self.estimate_mpm_cutoff(seg, sample_rate, fmin_hz, fmax_hz, MPM_CUTOFF_K)
    }

    /// Estimate F0 (Hz) with explicit MPM peak selection cutoff `k_cutoff` (default `0.93`).
    pub fn estimate_mpm_cutoff(
        &mut self,
        seg: &[f32],
        sample_rate: u32,
        fmin_hz: f64,
        fmax_hz: f64,
        k_cutoff: f64,
    ) -> Option<f64> {
        if sample_rate == 0 || seg.len() < MIN_SEGMENT_SAMPLES || fmin_hz <= 0.0 || fmax_hz <= fmin_hz
        {
            return None;
        }
        let sr = sample_rate as f64;
        let tau_min = (sr / fmax_hz).floor().max(2.0) as usize;
        let mut tau_max = ((sr / fmin_hz).ceil() as usize).min(self.tau_max);
        let w = if seg.len() > tau_max + 258 {
            (seg.len() - tau_max - 2).min(self.w_max)
        } else {
            // Short high-pitched segments: gracefully reduce lag search so short notes still track.
            let min_w = (seg.len() / 2).max(128);
            if seg.len() <= min_w + 2 {
                return None;
            }
            tau_max = tau_max.min(seg.len() - min_w - 2);
            if tau_max < tau_min + 2 {
                return None;
            }
            min_w.min(self.w_max)
        };

        let len_b = w + tau_max + 2;
        if len_b > seg.len() || len_b > self.plan.n {
            return None;
        }

        // Compute mean & sanitize any non-finite samples in a single linear pass.
        let mut sum = 0.0f64;
        for &s in &seg[..len_b] {
            if s.is_finite() {
                sum += s as f64;
            }
        }
        let mean = sum / (len_b as f64);

        // Energy prefix sum + real-packed buffer fill (a[0..w] in re, b[0..len_b] in im).
        self.z_re.fill(0.0);
        self.z_im.fill(0.0);
        self.pref[0] = 0.0;
        let mut acc = 0.0f64;
        for i in 0..len_b {
            let raw = if seg[i].is_finite() {
                seg[i] as f64
            } else {
                0.0
            };
            let v = raw - mean;
            acc += v * v;
            self.pref[i + 1] = acc;
            let vf = v as f32;
            if i < w {
                self.z_re[i] = vf;
            }
            self.z_im[i] = vf;
        }
        if acc < MIN_ENERGY_FLOOR {
            return None;
        }
        let e_a = self.pref[w];

        // 1 forward complex FFT computes both A[k] and B[k].
        self.plan.exec(&mut self.z_re, &mut self.z_im, false);

        // conj(A[k]) * B[k] directly from packed spectrum Z[k], Z[N-k].
        let n = self.plan.n;
        let half = n / 2;
        self.c_re[0] = self.z_re[0] * self.z_im[0];
        self.c_im[0] = 0.0;
        self.c_re[half] = self.z_re[half] * self.z_im[half];
        self.c_im[half] = 0.0;
        for k in 1..half {
            let nk = n - k;
            let zr1 = self.z_re[k];
            let zi1 = self.z_im[k];
            let zr2 = self.z_re[nk];
            let zi2 = self.z_im[nk];
            let ar = 0.5 * (zr1 + zr2);
            let ai = 0.5 * (zi1 - zi2);
            let br = 0.5 * (zi1 + zi2);
            let bi = -0.5 * (zr1 - zr2);
            let cr = ar * br + ai * bi;
            let ci = ar * bi - ai * br;
            self.c_re[k] = cr;
            self.c_im[k] = ci;
            self.c_re[nk] = cr;
            self.c_im[nk] = -ci;
        }

        // 1 inverse complex FFT yields exact linear cross-correlation r_ab[tau] for tau in 0..=tau_max+1.
        self.plan.exec(&mut self.c_re, &mut self.c_im, true);

        for tau in 0..=tau_max + 1 {
            let e_b = self.pref[tau + w] - self.pref[tau];
            let denom = e_a + e_b;
            self.curve[tau] = if denom > 1e-18 {
                2.0 * self.c_re[tau] as f64 / denom
            } else {
                0.0
            };
        }

        // Collect positive-lobe peaks in [tau_min, tau_max].
        self.peaks.clear();
        let mut in_pos = false;
        let mut cur_idx = 0usize;
        let mut cur_val = -1.0f64;
        for tau in 1..=tau_max + 1 {
            let v = self.curve[tau];
            if !in_pos {
                if v > 0.0 && self.curve[tau - 1] <= 0.0 {
                    in_pos = true;
                    cur_idx = tau;
                    cur_val = v;
                }
            } else if v >= 0.0 {
                if v > cur_val {
                    cur_val = v;
                    cur_idx = tau;
                }
            } else {
                if cur_idx >= tau_min && cur_idx <= tau_max {
                    self.peaks.push((cur_idx, cur_val));
                }
                in_pos = false;
            }
        }
        if in_pos && cur_idx >= tau_min && cur_idx <= tau_max {
            self.peaks.push((cur_idx, cur_val));
        }
        if self.peaks.is_empty() {
            return None;
        }

        let max_val = self
            .peaks
            .iter()
            .map(|&(_, v)| v)
            .fold(f64::NEG_INFINITY, f64::max);
        if max_val < MPM_MIN_CONFIDENCE {
            return None;
        }
        let thresh = k_cutoff * max_val;
        let chosen = self.peaks.iter().find(|&&(_, v)| v >= thresh)?.0;
        let delta = if chosen > 1 && chosen + 1 <= tau_max + 1 {
            parabolic_interp(
                self.curve[chosen - 1],
                self.curve[chosen],
                self.curve[chosen + 1],
            )
        } else {
            0.0
        };
        let lag = chosen as f64 + delta;
        if lag <= 0.0 || !lag.is_finite() {
            None
        } else {
            Some(sr / lag)
        }
    }

    /// Estimate median F0 and IQR (cents) across evenly spaced hops inside a vowel-core segment.
    pub fn estimate_median_and_iqr(
        &mut self,
        seg: &[f32],
        sample_rate: u32,
        fmin_hz: f64,
        fmax_hz: f64,
    ) -> (Option<f64>, Option<f64>) {
        if seg.len() < MIN_SEGMENT_SAMPLES || sample_rate == 0 {
            return (None, None);
        }
        let win_target = (self.w_max + self.tau_max + 2).min(seg.len());
        let slack = seg.len().saturating_sub(win_target);
        let hop_step = (sample_rate as usize / 50).max(1); // ~20 ms
        let n_hops = if slack < hop_step {
            1
        } else {
            (slack / hop_step).clamp(3, 9)
        };

        let mut f0s = Vec::with_capacity(n_hops);
        if n_hops == 1 {
            if let Some(f) = self.estimate_mpm(seg, sample_rate, fmin_hz, fmax_hz) {
                f0s.push(f);
            }
        } else {
            for k in 0..n_hops {
                let start = (k * slack) / (n_hops - 1);
                let end = (start + win_target).min(seg.len());
                if let Some(f) = self.estimate_mpm(&seg[start..end], sample_rate, fmin_hz, fmax_hz)
                {
                    f0s.push(f);
                }
            }
        }

        if f0s.is_empty() {
            return (None, None);
        }
        f0s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mid = f0s.len() / 2;
        let median = if f0s.len() % 2 == 1 {
            f0s[mid]
        } else {
            0.5 * (f0s[mid - 1] + f0s[mid])
        };
        let iqr_cents = if f0s.len() >= 3 {
            let q1 = f0s[f0s.len() / 4];
            let q3 = f0s[(f0s.len() * 3) / 4];
            Some((1200.0 * (q3 / q1).log2()).abs())
        } else {
            Some(0.0)
        };
        (Some(median), iqr_cents)
    }
}

#[inline]
fn compute_peak_rms_dbfs(samples: &[f32]) -> (f64, f64, usize) {
    if samples.is_empty() {
        return (-240.0, -240.0, 0);
    }
    let mut peak = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut clip = 0usize;
    for &s in samples {
        if !s.is_finite() {
            clip += 1;
            continue;
        }
        let a = (s as f64).abs();
        if a > peak {
            peak = a;
        }
        if s.abs() >= CLIPPING_SAMPLE_ABS {
            clip += 1;
        }
        sum_sq += a * a;
    }
    let rms = (sum_sq / samples.len() as f64).sqrt();
    let peak_dbfs = 20.0 * peak.max(1e-12).log10();
    let rms_dbfs = 20.0 * rms.max(1e-12).log10();
    (peak_dbfs, rms_dbfs, clip)
}

/// Zero-crossing rate in Hz: `0.5 * sr * count(sign changes) / (N - 1)`.
pub fn compute_zcr_hz(samples: &[f32], sample_rate: u32) -> f64 {
    if samples.len() < 2 || sample_rate == 0 {
        return 0.0;
    }
    let mut prev_neg = samples[0].is_finite() && samples[0] < 0.0;
    let mut crossings = 0usize;
    for &s in &samples[1..] {
        let neg = s.is_finite() && s < 0.0;
        if neg != prev_neg {
            crossings += 1;
        }
        prev_neg = neg;
    }
    0.5 * (sample_rate as f64) * (crossings as f64) / ((samples.len() - 1) as f64)
}

#[inline]
fn raised_cosine_bandpass(freq: f64, lo_outer: f64, lo_inner: f64, hi_inner: f64, hi_outer: f64) -> f32 {
    if freq <= lo_outer || freq >= hi_outer {
        0.0
    } else if freq >= lo_inner && freq <= hi_inner {
        1.0
    } else if freq < lo_inner {
        let t = (freq - lo_outer) / (lo_inner - lo_outer);
        (0.5 - 0.5 * (std::f64::consts::PI * t).cos()) as f32
    } else {
        let t = (hi_outer - freq) / (hi_outer - hi_inner);
        (0.5 - 0.5 * (std::f64::consts::PI * t).cos()) as f32
    }
}

/// Compute Phase 0 objective quality metrics on a mono buffer.
/// HNR uses a Boersma Hann-window-corrected autocorrelation harmonicity proxy.
pub fn compute_quality_metrics(
    mono: &[f32],
    sample_rate: u32,
    fmin_hz: f64,
    fmax_hz: f64,
    ref_mono: Option<&[f32]>,
) -> QualityMetrics {
    compute_quality_metrics_with_void_db(mono, sample_rate, fmin_hz, fmax_hz, ref_mono).0
}

fn compute_quality_metrics_with_void_db(
    mono: &[f32],
    sample_rate: u32,
    fmin_hz: f64,
    fmax_hz: f64,
    ref_mono: Option<&[f32]>,
) -> (QualityMetrics, Option<f64>) {
    let (peak_dbfs, rms_dbfs, clipping_samples) = compute_peak_rms_dbfs(mono);
    let crest_db = if mono.is_empty() || peak_dbfs <= -239.0 {
        0.0
    } else {
        peak_dbfs - rms_dbfs
    };
    let zcr_hz = compute_zcr_hz(mono, sample_rate);
    let zcr_ratio_vs_ref = ref_mono.map(|r| {
        let ref_zcr = compute_zcr_hz(r, sample_rate);
        round_to(zcr_hz / ref_zcr.max(1.0), 3)
    });

    if mono.is_empty() || sample_rate == 0 {
        return (
            QualityMetrics {
                peak_dbfs: round_to(peak_dbfs, 2),
                rms_dbfs: round_to(rms_dbfs, 2),
                crest_db: round_to(crest_db, 2),
                clipping_samples,
                zcr_hz: round_to(zcr_hz, 1),
                zcr_ratio_vs_ref,
                hnr_voiced_db: None,
                hnr_6_10k_db: None,
                hnr_method: "boersma_window_corrected_autocorr_proxy",
                spectral_tilt_db_per_oct: 0.0,
                e_ih_flatness: None,
                e_ih_tilt_db_per_oct: None,
                e_ih_status: "UNVOICED",
                bands_db: BandEnergyDb {
                    lt_200_hz: -120.0,
                    b_200_1k_hz: -120.0,
                    b_1k_3k_hz: -120.0,
                    b_3k_6k_hz: -120.0,
                    b_6k_10k_hz: -120.0,
                    b_10k_16k_hz: -120.0,
                    gt_16k_hz: -120.0,
                },
            },
            None,
        );
    }

    let sr = sample_rate as f64;
    let win_len = 2048usize.min(mono.len().next_power_of_two().max(256));
    let nfft = (win_len * 2).max(1024).next_power_of_two();
    let plan = FftPlan::new(nfft);

    // Build Hann window and its autocorrelation acf_win[tau] for Boersma bias correction.
    let mut hann = vec![0.0f32; win_len];
    for (i, w) in hann.iter_mut().enumerate() {
        let den = (win_len.saturating_sub(1)).max(1) as f64;
        *w = (0.5 - 0.5 * (TAU * i as f64 / den).cos()) as f32;
    }

    let mut re = vec![0.0f32; nfft];
    let mut im = vec![0.0f32; nfft];
    let mut bre = vec![0.0f32; nfft];
    let mut bim = vec![0.0f32; nfft];

    re[..win_len].copy_from_slice(&hann);
    plan.exec(&mut re, &mut im, false);
    for k in 0..nfft {
        re[k] = re[k] * re[k] + im[k] * im[k];
        im[k] = 0.0;
    }
    plan.exec(&mut re, &mut im, true);
    let acf_win0 = (re[0] as f64).max(1e-12);
    let max_lag_win = win_len / 2;
    let mut acf_win = vec![1.0f64; max_lag_win + 1];
    for tau in 0..=max_lag_win {
        acf_win[tau] = ((re[tau] as f64) / acf_win0).max(1e-6);
    }

    let tau_min = (sr / fmax_hz.max(1.0)).floor().max(2.0) as usize;
    let tau_max = ((sr / fmin_hz.max(1.0)).ceil() as usize).min(max_lag_win.saturating_sub(2));
    let bin_hz = sr / nfft as f64;
    let nyq = sr * 0.5;
    let n_bins = nfft / 2;

    // Precompute smooth 6-10 kHz bandpass weights for harmonicity proxy.
    let mut bp_mask = vec![0.0f32; n_bins + 1];
    if nyq > 6000.0 {
        for (k, m) in bp_mask.iter_mut().enumerate() {
            let f = k as f64 * bin_hz;
            *m = raised_cosine_bandpass(f, 5500.0, 6000.0, 10_000.0, 10_500.0);
        }
    }

    let mut band_energy = [0.0f64; 7];
    let mut total_energy = 0.0f64;
    let mut hnr_vals = Vec::new();
    let mut hnr_hf_vals = Vec::new();
    let mut void_psd_sum = vec![0.0f64; n_bins + 1];
    let mut void_psd_cnt = vec![0u32; n_bins + 1];
    let mut void_energy_acc = 0.0f64;
    let mut voiced_full_energy_acc = 0.0f64;
    let mut psd = vec![0.0f64; n_bins + 1];

    let slack = mono.len().saturating_sub(win_len);
    let n_frames = if slack == 0 {
        1
    } else {
        (slack / (win_len / 2) + 1).clamp(1, QUALITY_MAX_FRAMES)
    };

    for f_idx in 0..n_frames {
        let start = if n_frames == 1 {
            0
        } else {
            (f_idx * slack) / (n_frames - 1)
        };
        re.fill(0.0);
        im.fill(0.0);
        let copy_len = win_len.min(mono.len() - start);

        let mut mean = 0.0f64;
        let mut frame_pow = 0.0f64;
        for i in 0..copy_len {
            let v = if mono[start + i].is_finite() {
                mono[start + i] as f64
            } else {
                0.0
            };
            mean += v;
        }
        mean /= copy_len.max(1) as f64;
        for i in 0..copy_len {
            let raw = if mono[start + i].is_finite() {
                mono[start + i] as f64
            } else {
                0.0
            };
            let v = raw - mean;
            frame_pow += v * v;
            re[i] = (v as f32) * hann[i];
        }
        let frame_rms_db = 20.0 * (frame_pow / copy_len.max(1) as f64).sqrt().max(1e-12).log10();

        plan.exec(&mut re, &mut im, false);

        // Accumulate power spectrum into the 7 standard bands + prepare full/band PSDs.
        bre.fill(0.0);
        bim.fill(0.0);
        for k in 0..=n_bins {
            let p = (re[k] as f64) * (re[k] as f64) + (im[k] as f64) * (im[k] as f64);
            let weight = if k == 0 || k == n_bins { 1.0 } else { 2.0 };
            let ep = p * weight;
            total_energy += ep;
            let freq = k as f64 * bin_hz;
            let b = if freq < 200.0 {
                0
            } else if freq < 1000.0 {
                1
            } else if freq < 3000.0 {
                2
            } else if freq < 6000.0 {
                3
            } else if freq < 10_000.0 {
                4
            } else if freq < 16_000.0 {
                5
            } else {
                6
            };
            band_energy[b] += ep;

            let pf = p as f32;
            psd[k] = p;
            re[k] = pf;
            im[k] = 0.0;
            let mk = bp_mask[k];
            bre[k] = pf * mk * mk;
            if k > 0 && k < n_bins {
                let nk = nfft - k;
                re[nk] = pf;
                im[nk] = 0.0;
                bre[nk] = bre[k];
            }
        }

        // Boersma window-corrected HNR proxy on active frames.
        if frame_rms_db > -45.0 && tau_max > tau_min && copy_len >= 256 {
            plan.exec(&mut re, &mut im, true);
            let acf0 = re[0] as f64;
            if acf0 > 1e-12 {
                let mut best_tau = 0usize;
                let mut best_r = -1.0f64;
                for tau in tau_min..=tau_max {
                    let r = (re[tau] as f64 / acf0) / acf_win[tau];
                    if r > best_r {
                        best_r = r;
                        best_tau = tau;
                    }
                }
                if best_r >= 0.35 && best_tau > 0 {
                    let r_clamped = best_r.clamp(1e-6, 1.0 - 1e-6);
                    let hnr = 10.0 * (r_clamped / (1.0 - r_clamped)).log10();
                    hnr_vals.push(hnr);

                    // Native ECHOGRAM Channel-1 (`E_ih`) Welch-averaged inter-harmonic void PSD (1–12 kHz).
                    // Parabolic sub-sample lag refinement prevents harmonic-notch drift at high harmonics.
                    let tau_refined = if best_tau > tau_min && best_tau < tau_max {
                        let rm = (re[best_tau - 1] as f64 / acf0) / acf_win[best_tau - 1];
                        let r0 = best_r;
                        let rp = (re[best_tau + 1] as f64 / acf0) / acf_win[best_tau + 1];
                        let den = rm - 2.0 * r0 + rp;
                        if den.abs() > 1e-12 {
                            best_tau as f64 + (0.5 * (rm - rp) / den).clamp(-0.5, 0.5)
                        } else {
                            best_tau as f64
                        }
                    } else {
                        best_tau as f64
                    };
                    let f0_hz = sr / tau_refined.max(1.0);
                    if f0_hz >= 55.0 && nyq > 2000.0 {
                        let notch_hz = (0.28 * f0_hz).max(2.5 * bin_hz).min(0.45 * f0_hz);
                        let max_void_hz = 12_000.0f64.min(nyq * 0.95);
                        let k_lo = ((1000.0 / bin_hz).ceil() as usize).max(1);
                        let k_hi = ((max_void_hz / bin_hz).floor() as usize).min(n_bins);
                        let k_full_lo = ((80.0 / bin_hz).ceil() as usize).max(1);
                        let k_full_hi = ((16_000.0f64.min(nyq * 0.95) / bin_hz).floor() as usize)
                            .min(n_bins);
                        for &pk in psd.iter().take(k_full_hi + 1).skip(k_full_lo) {
                            voiced_full_energy_acc += pk;
                        }
                        for (k, &pk) in psd.iter().enumerate().take(k_hi + 1).skip(k_lo) {
                            let freq = k as f64 * bin_hz;
                            let nearest_h = (freq / f0_hz).round().max(1.0);
                            if (freq - nearest_h * f0_hz).abs() > notch_hz {
                                void_psd_sum[k] += pk;
                                void_psd_cnt[k] += 1;
                                void_energy_acc += pk;
                            }
                        }
                    }

                    // Band-limited 6-10 kHz harmonicity proxy at the voiced fundamental lag.
                    if nyq > 6000.0 {
                        plan.exec(&mut bre, &mut bim, true);
                        let b0 = bre[0] as f64;
                        // Only score frames with meaningful 6-10 kHz energy relative to fullband.
                        if b0 > acf0 * 1e-5 && b0 > 1e-12 {
                            let lo = best_tau.saturating_sub(1).max(tau_min);
                            let hi = (best_tau + 1).min(tau_max);
                            let mut r_hf = -1.0f64;
                            for t in lo..=hi {
                                let cand = (bre[t] as f64 / b0) / acf_win[t];
                                if cand > r_hf {
                                    r_hf = cand;
                                }
                            }
                            if r_hf.is_finite() {
                                let rc = r_hf.clamp(1e-4, 1.0 - 1e-6);
                                hnr_hf_vals.push(10.0 * (rc / (1.0 - rc)).log10());
                            }
                        }
                    }
                }
            }
        }
    }

    let tot = total_energy.max(1e-30);
    let mut bands_raw = [-120.0f64; 7];
    for i in 0..7 {
        let ratio = (band_energy[i] / tot).max(1e-12);
        bands_raw[i] = (10.0 * ratio.log10()).max(-120.0);
    }

    // Linear regression slope of band dB vs log2(center_hz) for bands inside Nyquist.
    let centers: [(f64, f64); 7] = [
        (0.0, 100.0),
        (200.0, 447.2136),
        (1000.0, 1732.0508),
        (3000.0, 4242.6407),
        (6000.0, 7745.9667),
        (10_000.0, 12_649.1106),
        (16_000.0, 20_000.0),
    ];
    let mut xs = Vec::with_capacity(7);
    let mut ys = Vec::with_capacity(7);
    for (i, &(lo_edge, center)) in centers.iter().enumerate() {
        if lo_edge < nyq {
            let c_hz = center.min(nyq * 0.95).max(1.0);
            xs.push(c_hz.log2());
            ys.push(bands_raw[i]);
        }
    }
    let spectral_tilt = if xs.len() >= 2 {
        let n = xs.len() as f64;
        let mx = xs.iter().sum::<f64>() / n;
        let my = ys.iter().sum::<f64>() / n;
        let mut cov = 0.0f64;
        let mut var = 0.0f64;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let dx = x - mx;
            cov += dx * (y - my);
            var += dx * dx;
        }
        if var > 1e-12 {
            cov / var
        } else {
            0.0
        }
    } else {
        0.0
    };

    let mean_opt = |v: &[f64]| -> Option<f64> {
        if v.is_empty() {
            None
        } else {
            Some(round_to(v.iter().sum::<f64>() / v.len() as f64, 2))
        }
    };

    // Compute Welch-averaged 1–12 kHz inter-harmonic void flatness & dB/oct tilt.
    let mut v_sum_p = 0.0f64;
    let mut v_sum_log_p = 0.0f64;
    let mut v_sx = 0.0f64;
    let mut v_sy = 0.0f64;
    let mut v_sxx = 0.0f64;
    let mut v_sxy = 0.0f64;
    let mut v_n = 0usize;
    for k in 0..=n_bins {
        if void_psd_cnt[k] > 0 {
            let p_mean = (void_psd_sum[k] / void_psd_cnt[k] as f64).max(1e-24);
            let freq = k as f64 * bin_hz;
            v_sum_p += p_mean;
            v_sum_log_p += p_mean.ln();
            let x = freq.log2();
            let y = 10.0 * p_mean.log10();
            v_sx += x;
            v_sy += y;
            v_sxx += x * x;
            v_sxy += x * y;
            v_n += 1;
        }
    }
    let e_ih_flatness = if v_n >= 8 && v_sum_p > 1e-24 {
        let arith = v_sum_p / v_n as f64;
        let geom = (v_sum_log_p / v_n as f64).exp();
        Some(round_to((geom / arith).clamp(0.0, 1.0), 4))
    } else {
        None
    };
    let e_ih_tilt_db_per_oct = if v_n >= 8 {
        let tn = v_n as f64;
        let var_x = v_sxx - (v_sx * v_sx) / tn;
        if var_x > 1e-12 {
            Some(round_to((v_sxy - (v_sx * v_sy) / tn) / var_x, 2))
        } else {
            None
        }
    } else {
        None
    };
    let e_ih_status = match (e_ih_flatness, e_ih_tilt_db_per_oct) {
        (None, _) => "UNVOICED",
        (Some(flat), _) if flat < 0.015 => "VACUUM_VOID",
        (Some(flat), Some(tilt)) if flat >= 0.30 && tilt > 1.0 => "WHITE_HISS_OVERSHOOT",
        _ => "CLEAN",
    };

    let e_ih_share_db = if v_n >= 8 && voiced_full_energy_acc > 1e-24 {
        let ratio = (void_energy_acc / voiced_full_energy_acc).max(1e-12);
        Some(round_to((10.0 * ratio.log10()).clamp(-120.0, 0.0), 2))
    } else {
        None
    };

    (
        QualityMetrics {
            peak_dbfs: round_to(peak_dbfs, 2),
            rms_dbfs: round_to(rms_dbfs, 2),
            crest_db: round_to(crest_db, 2),
            clipping_samples,
            zcr_hz: round_to(zcr_hz, 1),
            zcr_ratio_vs_ref,
            hnr_voiced_db: mean_opt(&hnr_vals),
            hnr_6_10k_db: mean_opt(&hnr_hf_vals),
            hnr_method: "boersma_window_corrected_autocorr_proxy",
            spectral_tilt_db_per_oct: round_to(spectral_tilt, 2),
            e_ih_flatness,
            e_ih_tilt_db_per_oct,
            e_ih_status,
            bands_db: BandEnergyDb {
                lt_200_hz: round_to(bands_raw[0], 2),
                b_200_1k_hz: round_to(bands_raw[1], 2),
                b_1k_3k_hz: round_to(bands_raw[2], 2),
                b_3k_6k_hz: round_to(bands_raw[3], 2),
                b_6k_10k_hz: round_to(bands_raw[4], 2),
                b_10k_16k_hz: round_to(bands_raw[5], 2),
                gt_16k_hz: round_to(bands_raw[6], 2),
            },
        },
        e_ih_share_db,
    )
}

/// Pure-Rust in-RAM PCM acoustic quality verifier reusing the native ECHOGRAM Channel-1 (`E_ih`),
/// Wiener-Khinchin `MPM-FFT` F0 tracker, and peak/RMS/clipping counters.
///
/// Accepts interleaved mono (`channels == 1`) or stereo (`channels == 2`) `f32` PCM buffers
/// (mixing down to mono cleanly for pitch & spectral `E_ih` analysis while checking all raw
/// channels for peak and clipping `|x| >= 0.9999`).
pub fn verify_pcm_metrics(
    samples: &[f32],
    sample_rate: u32,
    channels: u32,
) -> Result<PcmVerifyMetrics, String> {
    if sample_rate == 0 {
        return Err("invalid sample_rate == 0".to_string());
    }
    if channels != 1 && channels != 2 {
        return Err(format!("invalid channels {channels} (expected 1 or 2)"));
    }

    let ch = channels as usize;
    let frames = samples.len() / ch;
    let valid_samples = &samples[..frames * ch];
    let duration_sec = round_to(frames as f64 / sample_rate as f64, 4);

    let (peak_linear, peak_dbfs, rms_dbfs, clipped_samples) = if valid_samples.is_empty() {
        (0.0, -240.0, -240.0, 0usize)
    } else {
        let mut peak = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut clipped = 0usize;
        for &s in valid_samples {
            if !s.is_finite() {
                clipped += 1;
                continue;
            }
            let a = (s as f64).abs();
            if a > peak {
                peak = a;
            }
            if s.abs() >= PCM_CLIPPING_SAMPLE_ABS {
                clipped += 1;
            }
            sum_sq += a * a;
        }
        let rms = (sum_sq / valid_samples.len() as f64).sqrt();
        let pk_db = 20.0 * peak.max(1e-12).log10();
        let rms_db = 20.0 * rms.max(1e-12).log10();
        (
            round_to(peak, 6),
            round_to(pk_db, 2),
            round_to(rms_db, 2),
            clipped,
        )
    };

    let mono: Cow<'_, [f32]> = if channels == 1 {
        Cow::Borrowed(valid_samples)
    } else {
        let mut down = Vec::with_capacity(frames);
        for i in 0..frames {
            let l = valid_samples[2 * i];
            let r = valid_samples[2 * i + 1];
            let lf = if l.is_finite() { l } else { 0.0 };
            let rf = if r.is_finite() { r } else { 0.0 };
            down.push(0.5 * (lf + rf));
        }
        Cow::Owned(down)
    };

    let median_f0_hz = if mono.len() >= MIN_SEGMENT_SAMPLES {
        let mut estimator = PitchEstimator::new(sample_rate, DEFAULT_FMIN_HZ);
        let win_target = (estimator.w_max + estimator.tau_max + 2).min(mono.len());
        let slack = mono.len().saturating_sub(win_target);
        let hop_step = (sample_rate as usize / 25).max(1); // ~40 ms hops
        let n_hops = if slack < hop_step {
            1
        } else {
            (slack / hop_step + 1).clamp(3, 48)
        };
        let mut f0s = Vec::with_capacity(n_hops);
        if n_hops == 1 {
            if let Some(f) =
                estimator.estimate_mpm(&mono, sample_rate, DEFAULT_FMIN_HZ, DEFAULT_FMAX_HZ)
            {
                f0s.push(f);
            }
        } else {
            for k in 0..n_hops {
                let start = (k * slack) / (n_hops - 1);
                let end = (start + win_target).min(mono.len());
                if let Some(f) = estimator.estimate_mpm(
                    &mono[start..end],
                    sample_rate,
                    DEFAULT_FMIN_HZ,
                    DEFAULT_FMAX_HZ,
                ) {
                    f0s.push(f);
                }
            }
        }
        if f0s.is_empty() {
            0.0
        } else {
            f0s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = f0s.len() / 2;
            let med = if f0s.len() % 2 == 1 {
                f0s[mid]
            } else {
                0.5 * (f0s[mid - 1] + f0s[mid])
            };
            round_to(med, 2)
        }
    } else {
        0.0
    };

    let (quality, e_ih_share_db) = compute_quality_metrics_with_void_db(
        &mono,
        sample_rate,
        DEFAULT_FMIN_HZ,
        DEFAULT_FMAX_HZ,
        None,
    );
    let echogram_status = quality.e_ih_status;
    let echogram_e_ih_db = e_ih_share_db.unwrap_or(-120.0);
    let echogram_void_score = match quality.e_ih_flatness {
        None => 0.0,
        Some(flat) => {
            let pen_vacuum = if echogram_status == "VACUUM_VOID" {
                22.0
            } else {
                0.0
            };
            let pen_hiss = if echogram_status == "WHITE_HISS_OVERSHOOT" {
                20.0
            } else {
                0.0
            };
            let pen_clip = if clipped_samples > 0 { 5.0 } else { 0.0 };
            let pen_flat = ((flat - 0.20).abs() * 55.0).min(28.0);
            let pen_tilt = match quality.e_ih_tilt_db_per_oct {
                Some(tilt) => ((tilt - (-5.5)).abs() * 2.0).min(25.0),
                None => 10.0,
            };
            round_to(
                (100.0 - pen_vacuum - pen_hiss - pen_clip - pen_flat - pen_tilt).clamp(0.0, 100.0),
                2,
            )
        }
    };

    Ok(PcmVerifyMetrics {
        sample_rate,
        channels,
        duration_sec,
        peak_linear,
        peak_dbfs,
        rms_dbfs,
        clipped_samples,
        median_f0_hz,
        echogram_e_ih_db,
        echogram_void_score,
        echogram_status,
        e_ih_flatness: quality.e_ih_flatness,
        e_ih_tilt_db_per_oct: quality.e_ih_tilt_db_per_oct,
    })
}

/// Compute [`verify_pcm_metrics`] on an interleaved mono/stereo `f32` PCM buffer and emit
/// strict RFC-8259 compact JSON via [`crate::json::to_string_compact`].
pub fn verify_pcm_to_json(
    samples: &[f32],
    sample_rate: u32,
    channels: u32,
) -> Result<String, String> {
    let m = verify_pcm_metrics(samples, sample_rate, channels)?;
    let obj = JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("sample_rate".to_string(), JsonValue::Number(m.sample_rate as f64)),
        ("channels".to_string(), JsonValue::Number(m.channels as f64)),
        ("duration_sec".to_string(), JsonValue::Number(m.duration_sec)),
        ("peak_linear".to_string(), JsonValue::Number(m.peak_linear)),
        ("peak_dbfs".to_string(), JsonValue::Number(m.peak_dbfs)),
        ("rms_dbfs".to_string(), JsonValue::Number(m.rms_dbfs)),
        (
            "clipped_samples".to_string(),
            JsonValue::Number(m.clipped_samples as f64),
        ),
        ("median_f0_hz".to_string(), JsonValue::Number(m.median_f0_hz)),
        (
            "echogram_e_ih_db".to_string(),
            JsonValue::Number(m.echogram_e_ih_db),
        ),
        (
            "echogram_void_score".to_string(),
            JsonValue::Number(m.echogram_void_score),
        ),
        (
            "echogram_status".to_string(),
            JsonValue::String(m.echogram_status.to_string()),
        ),
        (
            "e_ih_flatness".to_string(),
            m.e_ih_flatness
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        ),
        (
            "e_ih_tilt_db_per_oct".to_string(),
            m.e_ih_tilt_db_per_oct
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        ),
    ]);
    Ok(json::to_string_compact(&obj))
}

/// Verify a mono audio buffer against target notes using `MPM-FFT` pitch tracking.
pub fn verify_audio(
    mono: &[f32],
    sample_rate: u32,
    notes: &[VerifyNote],
    cfg: &VerifyConfig,
) -> Result<VerifyReport, String> {
    if sample_rate == 0 {
        return Err("invalid sample_rate == 0".to_string());
    }
    if !cfg.bpm.is_finite() || cfg.bpm <= 0.0 {
        return Err(format!("invalid bpm {} (must be > 0)", cfg.bpm));
    }
    if !cfg.fmin_hz.is_finite() || !cfg.fmax_hz.is_finite() || cfg.fmin_hz <= 0.0 || cfg.fmax_hz <= cfg.fmin_hz
    {
        return Err(format!(
            "invalid pitch range fmin={}..fmax={}",
            cfg.fmin_hz, cfg.fmax_hz
        ));
    }
    if !cfg.pitch_tol_cents.is_finite() || cfg.pitch_tol_cents < 0.0 {
        return Err(format!("invalid pitch_tol_cents {}", cfg.pitch_tol_cents));
    }

    let sr = sample_rate as f64;
    let (peak_dbfs, rms_dbfs, _) = compute_peak_rms_dbfs(mono);
    let sec_per_beat = 60.0 / cfg.bpm;
    let delay_sec = if cfg.delay_ms.is_finite() && cfg.delay_ms > 0.0 {
        cfg.delay_ms * 0.001
    } else {
        0.0
    };

    let mut estimator = PitchEstimator::new(sample_rate, cfg.fmin_hz);
    let mut note_reports = Vec::with_capacity(notes.len());
    let mut issues = Vec::new();
    let mut abs_errs = Vec::new();

    for (i, note) in notes.iter().enumerate() {
        let (base_s, base_e) = note.vowel_span_sec.unwrap_or_else(|| {
            let s = cfg.preroll_sec + note.start_beat * sec_per_beat;
            let e = s + note.duration_beats.max(0.0) * sec_per_beat;
            (s, e)
        });
        let s_sec = base_s + delay_sec;
        let e_sec = base_e + delay_sec;
        let span = (e_sec - s_sec).max(0.0);

        let mid_s = ((s_sec + span * 0.25) * sr).round();
        let mid_e = ((s_sec + span * 0.75) * sr).round();
        let i0 = (mid_s.max(0.0) as usize).min(mono.len());
        let i1 = (mid_e.max(0.0) as usize).min(mono.len());
        let seg = if i1 > i0 { &mono[i0..i1] } else { &[] };

        let (_, seg_db, _) = compute_peak_rms_dbfs(seg);

        let effective_midi = note.midi.saturating_add(cfg.transpose);
        let target_midi_f64 = effective_midi as f64 + cfg.detune_cents / 100.0;
        let target_pitch = if cfg.transpose != 0 {
            midi_to_note_name(effective_midi)
        } else {
            note.pitch_name.clone()
        };

        let (f0_hz, f0_iqr_cents) =
            estimator.estimate_median_and_iqr(seg, sample_rate, cfg.fmin_hz, cfg.fmax_hz);
        let cents_err = f0_hz.map(|f| round_to((hz_to_midi(f) - target_midi_f64) * 100.0, 1));
        if let Some(e) = cents_err {
            abs_errs.push(e.abs());
        }

        let mut note_issues = Vec::new();
        if seg_db < SILENT_DBFS_THRESHOLD {
            note_issues.push("silent_or_dropped".to_string());
        }
        if let Some(err) = cents_err {
            if err.abs() > cfg.pitch_tol_cents {
                note_issues.push(format!("pitch_error_{:+.0}_cents", err));
            }
        }
        if let Some((lo, hi)) = cfg.voice_range_midi {
            if effective_midi < lo {
                note_issues.push("below_voicebank_range".to_string());
            }
            if effective_midi > hi {
                note_issues.push("above_voicebank_range".to_string());
            }
        }

        for code in &note_issues {
            issues.push(VerifyIssue {
                note_index: Some(i),
                bar: Some(note.bar),
                lyric: Some(note.lyric.clone()),
                code: code.clone(),
            });
        }

        note_reports.push(NoteReport {
            index: i,
            bar: note.bar,
            beat: note.beat,
            lyric: note.lyric.clone(),
            target_pitch,
            measured_f0_hz: f0_hz.map(|f| round_to(f, 2)),
            cents_error: cents_err,
            f0_iqr_cents: f0_iqr_cents.map(|q| round_to(q, 1)),
            rms_dbfs: round_to(seg_db, 1),
            issues: note_issues,
        });
    }

    if peak_dbfs > CLIPPING_RISK_DBFS {
        issues.push(VerifyIssue {
            note_index: None,
            bar: None,
            lyric: None,
            code: "clipping_risk".to_string(),
        });
    }

    let mean_abs_pitch_error_cents = if abs_errs.is_empty() {
        None
    } else {
        let sum: f64 = abs_errs.iter().sum();
        Some(round_to(sum / abs_errs.len() as f64, 2))
    };

    let quality = if cfg.quality {
        Some(compute_quality_metrics(
            mono,
            sample_rate,
            cfg.fmin_hz,
            cfg.fmax_hz,
            cfg.ref_mono.as_deref(),
        ))
    } else {
        None
    };

    let issue_count = issues.len();
    Ok(VerifyReport {
        ok: issue_count == 0,
        track: cfg.track_name.clone(),
        sample_rate,
        duration_sec: round_to(mono.len() as f64 / sr, 3),
        peak_dbfs: round_to(peak_dbfs, 2),
        rms_dbfs: round_to(rms_dbfs, 2),
        notes_checked: note_reports.len(),
        mean_abs_pitch_error_cents,
        issue_count,
        issues,
        notes: note_reports,
        quality,
        refine_steps: cfg.refine_steps,
        refine_sigma: cfg.refine_sigma,
    })
}

/// Read a WAV file (`pcm16`, `pcm24`, `f32`) downmixed to mono and verify it.
pub fn verify_wav_file<P: AsRef<Path>>(
    wav_path: P,
    notes: &[VerifyNote],
    cfg: &VerifyConfig,
) -> Result<VerifyReport, String> {
    let (sr, mono) = crate::wav::read_wav_mono(wav_path)?;
    verify_audio(&mono, sr, notes, cfg)
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_f64(out: &mut String, v: f64) {
    if !v.is_finite() {
        out.push_str("null");
    } else if v == 0.0 {
        out.push_str("0.0");
    } else {
        let _ = write!(out, "{}", v);
    }
}

fn push_json_opt_f64(out: &mut String, v: Option<f64>) {
    match v {
        Some(x) => push_json_f64(out, x),
        None => out.push_str("null"),
    }
}

fn push_json_opt_usize(out: &mut String, v: Option<usize>) {
    match v {
        Some(x) => {
            let _ = write!(out, "{}", x);
        }
        None => out.push_str("null"),
    }
}

fn push_json_opt_i64(out: &mut String, v: Option<i64>) {
    match v {
        Some(x) => {
            let _ = write!(out, "{}", x);
        }
        None => out.push_str("null"),
    }
}

fn push_json_opt_str(out: &mut String, v: Option<&str>) {
    match v {
        Some(s) => push_json_str(out, s),
        None => out.push_str("null"),
    }
}

impl VerifyReport {
    /// Serialize the report as valid RFC 8259 JSON with zero external dependencies.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512 + self.notes.len() * 160);
        out.push('{');
        out.push_str("\"ok\":");
        out.push_str(if self.ok { "true" } else { "false" });
        out.push_str(",\"track\":");
        push_json_str(&mut out, &self.track);
        out.push_str(",\"sample_rate\":");
        let _ = write!(out, "{}", self.sample_rate);
        out.push_str(",\"duration_sec\":");
        push_json_f64(&mut out, self.duration_sec);
        out.push_str(",\"peak_dbfs\":");
        push_json_f64(&mut out, self.peak_dbfs);
        out.push_str(",\"rms_dbfs\":");
        push_json_f64(&mut out, self.rms_dbfs);
        out.push_str(",\"notes_checked\":");
        let _ = write!(out, "{}", self.notes_checked);
        out.push_str(",\"mean_abs_pitch_error_cents\":");
        push_json_opt_f64(&mut out, self.mean_abs_pitch_error_cents);
        out.push_str(",\"issue_count\":");
        let _ = write!(out, "{}", self.issue_count);

        if let Some(steps) = self.refine_steps {
            out.push_str(",\"refine_steps\":");
            let _ = write!(out, "{}", steps);
        }
        if let Some(sigma) = self.refine_sigma {
            out.push_str(",\"refine_sigma\":");
            push_json_f64(&mut out, sigma);
        }

        out.push_str(",\"issues\":[");
        for (i, iss) in self.issues.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"note_index\":");
            push_json_opt_usize(&mut out, iss.note_index);
            out.push_str(",\"bar\":");
            push_json_opt_i64(&mut out, iss.bar);
            out.push_str(",\"lyric\":");
            push_json_opt_str(&mut out, iss.lyric.as_deref());
            out.push_str(",\"code\":");
            push_json_str(&mut out, &iss.code);
            out.push('}');
        }
        out.push(']');

        out.push_str(",\"notes\":[");
        for (i, n) in self.notes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"index\":");
            let _ = write!(out, "{}", n.index);
            out.push_str(",\"bar\":");
            let _ = write!(out, "{}", n.bar);
            out.push_str(",\"beat\":");
            push_json_f64(&mut out, n.beat);
            out.push_str(",\"lyric\":");
            push_json_str(&mut out, &n.lyric);
            out.push_str(",\"target_pitch\":");
            push_json_str(&mut out, &n.target_pitch);
            out.push_str(",\"measured_f0_hz\":");
            push_json_opt_f64(&mut out, n.measured_f0_hz);
            out.push_str(",\"cents_error\":");
            push_json_opt_f64(&mut out, n.cents_error);
            out.push_str(",\"f0_iqr_cents\":");
            push_json_opt_f64(&mut out, n.f0_iqr_cents);
            out.push_str(",\"rms_dbfs\":");
            push_json_f64(&mut out, n.rms_dbfs);
            out.push_str(",\"issues\":[");
            for (j, code) in n.issues.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                push_json_str(&mut out, code);
            }
            out.push_str("]}");
        }
        out.push(']');

        if let Some(q) = &self.quality {
            out.push_str(",\"quality\":{");
            out.push_str("\"peak_dbfs\":");
            push_json_f64(&mut out, q.peak_dbfs);
            out.push_str(",\"rms_dbfs\":");
            push_json_f64(&mut out, q.rms_dbfs);
            out.push_str(",\"crest_db\":");
            push_json_f64(&mut out, q.crest_db);
            out.push_str(",\"clipping_samples\":");
            let _ = write!(out, "{}", q.clipping_samples);
            out.push_str(",\"zcr_hz\":");
            push_json_f64(&mut out, q.zcr_hz);
            out.push_str(",\"zcr_ratio_vs_ref\":");
            push_json_opt_f64(&mut out, q.zcr_ratio_vs_ref);
            out.push_str(",\"hnr_voiced_db\":");
            push_json_opt_f64(&mut out, q.hnr_voiced_db);
            out.push_str(",\"hnr_6_10k_db\":");
            push_json_opt_f64(&mut out, q.hnr_6_10k_db);
            out.push_str(",\"hnr_method\":");
            push_json_str(&mut out, q.hnr_method);
            out.push_str(",\"spectral_tilt_db_per_oct\":");
            push_json_f64(&mut out, q.spectral_tilt_db_per_oct);
            out.push_str(",\"e_ih_flatness\":");
            push_json_opt_f64(&mut out, q.e_ih_flatness);
            out.push_str(",\"e_ih_tilt_db_per_oct\":");
            push_json_opt_f64(&mut out, q.e_ih_tilt_db_per_oct);
            out.push_str(",\"e_ih_status\":");
            push_json_str(&mut out, q.e_ih_status);
            out.push_str(",\"bands_db\":{");
            out.push_str("\"lt_200_hz\":");
            push_json_f64(&mut out, q.bands_db.lt_200_hz);
            out.push_str(",\"b_200_1k_hz\":");
            push_json_f64(&mut out, q.bands_db.b_200_1k_hz);
            out.push_str(",\"b_1k_3k_hz\":");
            push_json_f64(&mut out, q.bands_db.b_1k_3k_hz);
            out.push_str(",\"b_3k_6k_hz\":");
            push_json_f64(&mut out, q.bands_db.b_3k_6k_hz);
            out.push_str(",\"b_6k_10k_hz\":");
            push_json_f64(&mut out, q.bands_db.b_6k_10k_hz);
            out.push_str(",\"b_10k_16k_hz\":");
            push_json_f64(&mut out, q.bands_db.b_10k_16k_hz);
            out.push_str(",\"gt_16k_hz\":");
            push_json_f64(&mut out, q.bands_db.gt_16k_hz);
            out.push_str("}}");
        }

        out.push('}');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wav::{write_wav_mono_format, WavFormat};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    const SR: u32 = 48_000;

    struct TestRng(u64);
    impl TestRng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
        fn randn(&mut self) -> f64 {
            let u1 = self.next_f64().max(1e-12);
            let u2 = self.next_f64();
            (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
        }
    }

    fn midi_to_hz(m: i32) -> f64 {
        440.0 * 2.0f64.powf((m - 69) as f64 / 12.0)
    }

    fn synth_harmonic(
        f0_hz: f64,
        dur_s: f64,
        amp: f64,
        vib_cents: f64,
        vib_hz: f64,
        snr_db: Option<f64>,
        seed: u64,
    ) -> Vec<f32> {
        let n = (SR as f64 * dur_s).round() as usize;
        let amps: [f64; 10] = [1.0, 0.72, 0.55, 0.38, 0.27, 0.19, 0.14, 0.10, 0.07, 0.05];
        let nyq = SR as f64 * 0.45;
        let mut phase = 0.0f64;
        let mut x = Vec::with_capacity(n);
        let mut sig_pow = 0.0f64;
        for i in 0..n {
            let t = i as f64 / SR as f64;
            let vib_env = (t / 0.12).min(1.0);
            let cents = vib_env * vib_cents * (TAU * vib_hz * t).sin();
            let inst_f0 = f0_hz * 2.0f64.powf(cents / 1200.0);
            phase += TAU * inst_f0 / SR as f64;
            let mut s = 0.0f64;
            for (h, &a) in amps.iter().enumerate() {
                if (h + 1) as f64 * inst_f0 < nyq {
                    s += a * ((h + 1) as f64 * phase).sin();
                }
            }
            sig_pow += s * s;
            x.push(s);
        }
        let rms = (sig_pow / n.max(1) as f64).sqrt().max(1e-12);
        let gain = amp / rms;
        let mut rng = TestRng(seed);
        let noise_std = snr_db.map(|db| amp / 10.0f64.powf(db / 20.0)).unwrap_or(0.0);
        x.into_iter()
            .map(|s| (s * gain + if noise_std > 0.0 { rng.randn() * noise_std } else { 0.0 }) as f32)
            .collect()
    }

    fn percentile(sorted: &[f64], p: f64) -> f64 {
        let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    #[test]
    fn test_mpm_fft_accuracy_c2_to_c6_bass_vibrato_and_snr15() {
        let mut est = PitchEstimator::new(SR, DEFAULT_FMIN_HZ);
        assert_eq!(est.plan.n, 4096);

        // 1. Stationary SNR=15dB across C2 (MIDI 36 = 65.41 Hz) through C6 (MIDI 84 = 1046.50 Hz)
        let midis: Vec<i32> = (36..=84).step_by(2).collect();
        let mut errs = Vec::new();
        let mut oct_errs = 0usize;
        for (i, &m) in midis.iter().enumerate() {
            let f0 = midi_to_hz(m);
            let wav = synth_harmonic(f0, 0.5, 0.25, 0.0, 5.5, Some(15.0), 0x1000 + i as u64);
            let mid = &wav[wav.len() / 4..wav.len() * 3 / 4];
            let got = est
                .estimate_mpm(mid, SR, DEFAULT_FMIN_HZ, DEFAULT_FMAX_HZ)
                .unwrap_or_else(|| panic!("missed MIDI {} ({:.2} Hz)", m, f0));
            let err = (1200.0 * (got / f0).log2()).abs();
            if err > 600.0 {
                oct_errs += 1;
            }
            errs.push(err);
        }
        errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = percentile(&errs, 0.50);
        let p99 = percentile(&errs, 0.99);
        assert_eq!(oct_errs, 0, "octave errors detected on C2..C6 stationary SNR=15dB");
        assert!(p99 < 5.0, "MPM-FFT p99={:.2}c (expected <5.0c), p50={:.2}c", p99, p50);

        // 2. Explicit bass notes <110 Hz: C2 (65.4 Hz), F2 (87.3 Hz), G2 (98.0 Hz)
        for (midi, name) in [(36, "C2"), (41, "F2"), (43, "G2")] {
            let f0 = midi_to_hz(midi);
            let wav = synth_harmonic(f0, 0.5, 0.25, 0.0, 5.5, Some(15.0), 0xB000 + midi as u64);
            let mid = &wav[wav.len() / 4..wav.len() * 3 / 4];
            let got = est
                .estimate_mpm(mid, SR, DEFAULT_FMIN_HZ, DEFAULT_FMAX_HZ)
                .unwrap_or_else(|| panic!("missed bass note {} ({:.2} Hz)", name, f0));
            let err = (1200.0 * (got / f0).log2()).abs();
            assert!(
                err < 5.0,
                "bass {} ({:.2} Hz): got {:.2} Hz ({:.2}c err)",
                name,
                f0,
                got,
                err
            );
        }

        // 3. Vibrato +/-35c @ 5.5 Hz + SNR=15dB across C2..C6 (median across vowel core)
        let mut vib_errs = Vec::new();
        let mut vib_oct = 0usize;
        for (i, &m) in midis.iter().enumerate() {
            let f0 = midi_to_hz(m);
            let wav = synth_harmonic(f0, 0.6, 0.25, 35.0, 5.5, Some(15.0), 0x2000 + i as u64);
            let mid = &wav[wav.len() / 4..wav.len() * 3 / 4];
            let (got_opt, iqr_opt) =
                est.estimate_median_and_iqr(mid, SR, DEFAULT_FMIN_HZ, DEFAULT_FMAX_HZ);
            let got = got_opt.unwrap_or_else(|| panic!("missed vibrato MIDI {}", m));
            let err = (1200.0 * (got / f0).log2()).abs();
            if err > 600.0 {
                vib_oct += 1;
            }
            assert!(iqr_opt.unwrap_or(0.0) > 1.0, "expected vibrato IQR > 1c on MIDI {}", m);
            vib_errs.push(err);
        }
        vib_errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(vib_oct, 0, "octave errors on vibrato C2..C6 SNR=15dB");
        assert!(
            percentile(&vib_errs, 0.99) < 25.0,
            "vibrato p99 median error too high: {:.2}c (p50={:.2}c)",
            percentile(&vib_errs, 0.99),
            percentile(&vib_errs, 0.50)
        );

        // 4. Silence & tiny segments return None cleanly
        assert_eq!(est.estimate_mpm(&vec![0.0; 4096], SR, 60.0, 1200.0), None);
        assert_eq!(est.estimate_mpm(&vec![0.1; 100], SR, 60.0, 1200.0), None);

        // 5. DC-offset robustness
        let dc_wav: Vec<f32> = synth_harmonic(220.0, 0.4, 0.2, 0.0, 5.5, None, 99)
            .into_iter()
            .map(|s| s + 0.35)
            .collect();
        let got_dc = est.estimate_mpm(&dc_wav, SR, 60.0, 1200.0).unwrap();
        assert!((1200.0 * (got_dc / 220.0).log2()).abs() < 2.0);
    }

    #[test]
    fn test_issue_detection_preroll_vowel_core_and_derived_track() {
        let sr = SR as usize;
        // BPM 120 -> 0.5s/beat. Preroll 1.0s.
        // 5 notes (each 1 beat = 0.5s):
        //   0: C2 (36) clean, but below range (range G3=55..A5=81)
        //   1: A4 (69) clean
        //   2: A4 (69) silent/dropped
        //   3: A4 (69) +100c sharp (sung at Bb4)
        //   4: C6 (84) clean, but above range
        let mut mono = vec![0.0f32; sr * 4]; // 1.0s preroll + 2.5s notes + 0.5s tail
        let place = |buf: &mut [f32], start_s: f64, sig: &[f32]| {
            let st = (start_s * sr as f64).round() as usize;
            let len = sig.len().min(buf.len().saturating_sub(st));
            buf[st..st + len].copy_from_slice(&sig[..len]);
        };
        place(&mut mono, 1.0, &synth_harmonic(midi_to_hz(36), 0.5, 0.2, 0.0, 5.5, None, 1));
        place(&mut mono, 1.5, &synth_harmonic(midi_to_hz(69), 0.5, 0.2, 0.0, 5.5, None, 2));
        // note 2 intentionally silent
        place(&mut mono, 2.5, &synth_harmonic(midi_to_hz(70), 0.5, 0.2, 0.0, 5.5, None, 3));
        place(&mut mono, 3.0, &synth_harmonic(midi_to_hz(84), 0.5, 0.2, 0.0, 5.5, None, 4));
        // Inject one hot sample to trigger clipping_risk
        mono[sr / 2] = 0.99;

        let notes = vec![
            VerifyNote { bar: 1, beat: 0.0, start_beat: 0.0, duration_beats: 1.0, midi: 36, pitch_name: "C2".into(), lyric: "low".into(), vowel_span_sec: None },
            VerifyNote { bar: 1, beat: 1.0, start_beat: 1.0, duration_beats: 1.0, midi: 69, pitch_name: "A4".into(), lyric: "ok".into(), vowel_span_sec: None },
            VerifyNote { bar: 1, beat: 2.0, start_beat: 2.0, duration_beats: 1.0, midi: 69, pitch_name: "A4".into(), lyric: "drop".into(), vowel_span_sec: None },
            VerifyNote { bar: 1, beat: 3.0, start_beat: 3.0, duration_beats: 1.0, midi: 69, pitch_name: "A4".into(), lyric: "sharp".into(), vowel_span_sec: Some((2.55, 2.95)) },
            VerifyNote { bar: 2, beat: 0.0, start_beat: 4.0, duration_beats: 1.0, midi: 84, pitch_name: "C6".into(), lyric: "high".into(), vowel_span_sec: None },
        ];
        let cfg = VerifyConfig {
            track_name: "lead".into(),
            bpm: 120.0,
            preroll_sec: 1.0,
            pitch_tol_cents: 45.0,
            voice_range_midi: Some((55, 81)),
            ..VerifyConfig::default()
        };
        let rep = verify_audio(&mono, SR, &notes, &cfg).unwrap();
        assert!(!rep.ok);
        assert_eq!(rep.notes_checked, 5);
        assert!(rep.notes[0].issues.contains(&"below_voicebank_range".to_string()));
        assert!(rep.notes[0].cents_error.unwrap().abs() < 3.0);
        assert!(rep.notes[1].issues.is_empty());
        assert!(rep.notes[2].issues.contains(&"silent_or_dropped".to_string()));
        assert!(rep.notes[3].issues.iter().any(|c| c.starts_with("pitch_error_+")));
        assert!(rep.notes[4].issues.contains(&"above_voicebank_range".to_string()));
        assert!(rep.issues.iter().any(|iss| iss.note_index.is_none() && iss.code == "clipping_risk"));

        // Derived-track verify: +12 semitone transpose, +15c detune, +50ms delay
        let mut derived = vec![0.0f32; sr * 2];
        let target_hz = midi_to_hz(69 + 12) * 2.0f64.powf(15.0 / 1200.0);
        place(&mut derived, 1.05, &synth_harmonic(target_hz, 0.5, 0.2, 0.0, 5.5, None, 5));
        let d_notes = vec![VerifyNote {
            bar: 1,
            beat: 0.0,
            start_beat: 0.0,
            duration_beats: 1.0,
            midi: 69,
            pitch_name: "A4".into(),
            lyric: "hi".into(),
            vowel_span_sec: None,
        }];
        let d_cfg = VerifyConfig {
            track_name: "harmony".into(),
            bpm: 120.0,
            transpose: 12,
            detune_cents: 15.0,
            delay_ms: 50.0,
            voice_range_midi: Some((55, 84)),
            ..VerifyConfig::default()
        };
        let d_rep = verify_audio(&derived, SR, &d_notes, &d_cfg).unwrap();
        assert!(d_rep.ok, "derived verify failed: {:?}", d_rep.issues);
        assert_eq!(d_rep.notes[0].target_pitch, "A5");
        assert!(d_rep.notes[0].cents_error.unwrap().abs() < 3.0);
    }

    #[test]
    fn test_phase0_quality_metrics_and_json_rfc8259() {
        // Pure 440 Hz sine vs 3520 Hz sine for ZCR & bands
        let n = SR as usize;
        let s440: Vec<f32> = (0..n).map(|i| 0.5 * (TAU * 440.0 * i as f64 / SR as f64).sin() as f32).collect();
        let s3520: Vec<f32> = (0..n).map(|i| 0.5 * (TAU * 3520.0 * i as f64 / SR as f64).sin() as f32).collect();
        let q440 = compute_quality_metrics(&s440, SR, 60.0, 1200.0, None);
        let q3520 = compute_quality_metrics(&s3520, SR, 60.0, 1200.0, Some(&s440));
        assert!((q440.zcr_hz - 440.0).abs() < 2.0, "zcr440={}", q440.zcr_hz);
        assert!((q3520.zcr_hz - 3520.0).abs() < 5.0, "zcr3520={}", q3520.zcr_hz);
        assert!((q3520.zcr_ratio_vs_ref.unwrap() - 8.0).abs() < 0.1);
        assert!(q440.bands_db.b_200_1k_hz > -1.0);
        assert!(q3520.bands_db.b_3k_6k_hz > -1.0);
        assert!((q440.crest_db - 3.01).abs() < 0.1);
        assert_eq!(q440.clipping_samples, 0);

        // Bass-heavy vs bright spectral tilt + 7-band sanity
        let low: Vec<f32> = (0..n).map(|i| 0.5 * (TAU * 120.0 * i as f64 / SR as f64).sin() as f32).collect();
        let hi8k: Vec<f32> = (0..n).map(|i| 0.5 * (TAU * 8000.0 * i as f64 / SR as f64).sin() as f32).collect();
        let hi18k: Vec<f32> = (0..n).map(|i| 0.5 * (TAU * 18_000.0 * i as f64 / SR as f64).sin() as f32).collect();
        let ql = compute_quality_metrics(&low, SR, 60.0, 1200.0, None);
        let qh8 = compute_quality_metrics(&hi8k, SR, 60.0, 1200.0, None);
        let qh18 = compute_quality_metrics(&hi18k, SR, 60.0, 1200.0, None);
        assert!(ql.bands_db.lt_200_hz > -1.0);
        assert!(qh8.bands_db.b_6k_10k_hz > -1.0);
        assert!(qh18.bands_db.gt_16k_hz > -1.0);
        assert!(ql.spectral_tilt_db_per_oct < 0.0);
        assert!(qh18.spectral_tilt_db_per_oct > 0.0);

        // Clean vs noisy HNR (fullband & 6-10 kHz harmonicity proxy)
        let mut rng = TestRng(0xFEED);
        let mut make_hf_voice = |noise_amp: f64| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let t = i as f64 / SR as f64;
                    let mut s = 0.0;
                    for h in [1, 2, 3, 28, 30, 32, 35, 38] {
                        s += 0.1 * (TAU * (220.0 * h as f64) * t).sin();
                    }
                    (s + noise_amp * rng.randn()) as f32
                })
                .collect()
        };
        let clean = make_hf_voice(0.0);
        let noisy = make_hf_voice(0.12);
        let qc = compute_quality_metrics(&clean, SR, 60.0, 1200.0, None);
        let qn = compute_quality_metrics(&noisy, SR, 60.0, 1200.0, None);
        assert!(qc.hnr_voiced_db.unwrap() > 20.0, "clean hnr={:?}", qc.hnr_voiced_db);
        assert!(qc.hnr_voiced_db.unwrap() > qn.hnr_voiced_db.unwrap() + 5.0);
        assert!(qc.hnr_6_10k_db.unwrap() > qn.hnr_6_10k_db.unwrap() + 5.0);

        // Clipping sample counter
        let mut clipped = s440.clone();
        clipped[10] = 1.0;
        clipped[11] = -1.0;
        clipped[12] = f32::NAN;
        assert_eq!(compute_quality_metrics(&clipped, SR, 60.0, 1200.0, None).clipping_samples, 3);

        // End-to-end WAV file verify across pcm16/pcm24/f32 + JSON escaping check
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let p = std::env::temp_dir().join(format!("ursula_verify_e2e_{}.wav", nanos));
        let mut song = vec![0.0f32; SR as usize * 2];
        let note_sig = synth_harmonic(midi_to_hz(69), 0.5, 0.25, 0.0, 5.5, None, 42);
        song[SR as usize..SR as usize + note_sig.len()].copy_from_slice(&note_sig);
        write_wav_mono_format(&p, &song, SR, WavFormat::Float32).unwrap();
        let cfg = VerifyConfig {
            track_name: "lead\"\\\n\x07".into(),
            quality: true,
            refine_steps: Some(8),
            refine_sigma: Some(0.08),
            ..VerifyConfig::default()
        };
        let notes = vec![VerifyNote {
            bar: 1,
            beat: 0.0,
            start_beat: 0.0,
            duration_beats: 1.0,
            midi: 69,
            pitch_name: "A4".into(),
            lyric: "a\"b".into(),
            vowel_span_sec: None,
        }];
        let rep = verify_wav_file(&p, &notes, &cfg).unwrap();
        let _ = fs::remove_file(&p);
        assert!(rep.ok);
        let js = rep.to_json();
        assert!(js.contains("\"track\":\"lead\\\"\\\\\\n\\u0007\""));
        assert!(js.contains("\"lyric\":\"a\\\"b\""));
        assert!(js.contains("\"quality\":{"));
        assert!(js.contains("\"hnr_method\":\"boersma_window_corrected_autocorr_proxy\""));
        assert!(js.contains("\"e_ih_flatness\":"));
        assert!(js.contains("\"e_ih_tilt_db_per_oct\":"));
        assert!(js.contains("\"e_ih_status\":"));
        assert!(js.contains("\"refine_steps\":8"));
        assert!(js.contains("\"refine_sigma\":0.08"));
        assert!(!js.contains("NaN") && !js.contains("Infinity"));
    }

    #[test]
    fn test_echogram_e_ih_vacuum_void_white_hiss_and_clean_air() {
        let n = SR as usize / 2; // 0.5 s at 48 kHz
        let f0 = 261.6256f64; // C4
        let mut harm = vec![0.0f32; n];
        for (i, y) in harm.iter_mut().enumerate() {
            let t = i as f64 / SR as f64;
            let mut s = 0.0;
            for h in 1..=14 {
                s += (TAU * f0 * h as f64 * t).sin() / (h as f64);
            }
            *y = (0.35 * s) as f32;
        }

        // 1. Pure harmonic comb -> VACUUM_VOID (near-zero inter-harmonic flatness).
        let q_vac = compute_quality_metrics(&harm, SR, 60.0, 1200.0, None);
        assert_eq!(
            q_vac.e_ih_status, "VACUUM_VOID",
            "expected VACUUM_VOID, got {:?}",
            q_vac
        );
        assert!(q_vac.e_ih_flatness.unwrap() < 0.015);

        // 2. Harmonics + bright static white hiss -> WHITE_HISS_OVERSHOOT.
        let mut rng = TestRng(0x5EED_CAFE);
        let mut prev = 0.0f32;
        let mut hiss = harm.clone();
        for y in &mut hiss {
            let w = rng.randn() as f32;
            let bright = w - 0.72 * prev; // bright static fizz (> +1 dB/oct, high flatness)
            prev = w;
            *y += 0.06 * bright;
        }
        let q_hiss = compute_quality_metrics(&hiss, SR, 60.0, 1200.0, None);
        assert_eq!(
            q_hiss.e_ih_status, "WHITE_HISS_OVERSHOOT",
            "expected WHITE_HISS_OVERSHOOT, got {:?}",
            q_hiss
        );
        assert!(q_hiss.e_ih_flatness.unwrap() >= 0.30);
        assert!(q_hiss.e_ih_tilt_db_per_oct.unwrap() > 1.0);

        // 3. Harmonics + silky -6 dB/oct low-passed breath air -> CLEAN.
        let mut rng2 = TestRng(0xB4EA_7401);
        let mut lp = 0.0f32;
        let mut clean = harm.clone();
        for y in &mut clean {
            let w = rng2.randn() as f32;
            lp = 0.88 * lp + 0.12 * w; // gentle natural breath rolloff
            *y += 0.03 * lp;
        }
        let q_clean = compute_quality_metrics(&clean, SR, 60.0, 1200.0, None);
        assert_eq!(
            q_clean.e_ih_status, "CLEAN",
            "expected CLEAN, got {:?}",
            q_clean
        );
        assert!(q_clean.e_ih_tilt_db_per_oct.unwrap() < -2.0);
    }

    #[test]
    fn test_verify_pcm_metrics_and_json_mono_stereo_clipping_and_echogram() {
        // Reject invalid sample_rate / channels cleanly.
        assert!(verify_pcm_to_json(&[], 0, 1).is_err());
        assert!(verify_pcm_to_json(&[], SR, 0).is_err());
        assert!(verify_pcm_to_json(&[], SR, 3).is_err());

        // Empty / silent buffer reports UNVOICED, 0.0 F0, 0.0 void score.
        let silent = vec![0.0f32; SR as usize / 4];
        let s_json = verify_pcm_to_json(&silent, SR, 1).expect("silent verify");
        let s_val = json::parse(&s_json).expect("valid RFC-8259 JSON");
        assert_eq!(s_val.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(s_val.get("sample_rate").and_then(JsonValue::as_u64), Some(SR as u64));
        assert_eq!(s_val.get("channels").and_then(JsonValue::as_u64), Some(1));
        assert_eq!(s_val.get("median_f0_hz").and_then(JsonValue::as_f64), Some(0.0));
        assert_eq!(
            s_val.get("echogram_status").and_then(JsonValue::as_str),
            Some("UNVOICED")
        );
        assert_eq!(
            s_val.get("echogram_void_score").and_then(JsonValue::as_f64),
            Some(0.0)
        );

        // Voiced C4 harmonic comb + natural -6 dB/oct breath air -> CLEAN, high void_score, exact F0.
        let n = SR as usize / 2;
        let f0 = 261.6256f64;
        let mut rng = TestRng(0xB4EA_7401);
        let mut lp = 0.0f32;
        let mut mono_clean = vec![0.0f32; n];
        let mut mono_vac = vec![0.0f32; n];
        for i in 0..n {
            let t = i as f64 / SR as f64;
            let mut s = 0.0;
            for h in 1..=14 {
                s += (TAU * f0 * h as f64 * t).sin() / (h as f64);
            }
            let h_val = (0.30 * s) as f32;
            mono_vac[i] = h_val;
            let w = rng.randn() as f32;
            lp = 0.88 * lp + 0.12 * w;
            mono_clean[i] = h_val + 0.03 * lp;
        }

        // Stereo interleave with 2 clipped samples on right channel (|x| >= 0.9999) + 1 non-clipping 0.9995.
        let mut stereo = Vec::with_capacity(n * 2);
        for &s in &mono_clean {
            stereo.push(s);
            stereo.push(s);
        }
        stereo[1] = 0.9999;
        stereo[3] = -1.0;
        stereo[5] = 0.9995; // strictly below 0.9999 threshold

        let m_stereo = verify_pcm_metrics(&stereo, SR, 2).expect("stereo verify");
        assert_eq!(m_stereo.channels, 2);
        assert!((m_stereo.duration_sec - 0.5).abs() < 1e-3);
        assert_eq!(m_stereo.clipped_samples, 2);
        assert!((m_stereo.peak_linear - 1.0).abs() < 1e-5);
        assert!((m_stereo.median_f0_hz - f0).abs() < 2.0, "got f0={}", m_stereo.median_f0_hz);
        assert_eq!(m_stereo.echogram_status, "CLEAN");
        assert!(
            m_stereo.echogram_void_score > 75.0 && m_stereo.echogram_void_score <= 100.0,
            "expected high clean void_score, got {}",
            m_stereo.echogram_void_score
        );

        let m_vac = verify_pcm_metrics(&mono_vac, SR, 1).expect("vacuum verify");
        assert_eq!(m_vac.echogram_status, "VACUUM_VOID");
        assert!(
            m_vac.echogram_void_score < m_stereo.echogram_void_score,
            "VACUUM_VOID score ({}) must be below CLEAN score ({})",
            m_vac.echogram_void_score,
            m_stereo.echogram_void_score
        );
        assert!(
            m_vac.echogram_e_ih_db < m_stereo.echogram_e_ih_db,
            "VACUUM_VOID E_ih dB ({}) must be below CLEAN E_ih dB ({})",
            m_vac.echogram_e_ih_db,
            m_stereo.echogram_e_ih_db
        );

        // JSON round-trip check
        let js = verify_pcm_to_json(&stereo, SR, 2).expect("stereo json");
        let parsed = json::parse(&js).expect("strict RFC-8259 JSON parse");
        assert_eq!(parsed.get("clipped_samples").and_then(JsonValue::as_u64), Some(2));
        assert_eq!(
            parsed.get("echogram_status").and_then(JsonValue::as_str),
            Some("CLEAN")
        );
        assert!(!js.contains("NaN") && !js.contains("Infinity"));
    }
}
