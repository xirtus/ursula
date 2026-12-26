//! Zero-dependency pure-Rust physical acoustics engine for Ursula.
//!
//! Fuses verified biomechanical & aeroacoustic priors from `pms-education` and
//! `DEEPREACH_PHYSICS.md`:
//! - [`LfGlottalParams`] / [`LfGlottalSource`]: Exact zero-net-flow Fant (1985/1995)
//!   Liljencrants-Fant glottal pulse (`Oq`, `Rk`, `Ra`) with phase-coherent open-phase
//!   aspiration modulation (`35%` steady + `65%` open-phase modulated).
//! - [`PiriformFossaFilter`]: Dang–Honda (1997) hypopharyngeal side-branch antiformant
//!   notch (`4.3–4.9 kHz`, `Q ≈ 3.7–4.0`, configurable depth `0..-12 dB`).
//! - [`LipRadiationFilter`]: Levine–Schwinger radiation filter (`+6 dB/oct` gentle HF
//!   presence balance, normalized at `1 kHz`).
//! - [`BurgersBrassCarrier`]: Nonlinear brass shock-wave steepening (Hirschberg 1996 /
//!   Menguy–Gilbert 2000).
//! - [`BowedHelmholtzCarrier`]: Smooth `β`-parameterized bowed-string Helmholtz wave
//!   with softplus-hinged slip-phase-modulated rosin noise (`arXiv:2505.18950` inspired).
//! - [`ReedBeatingCarrier`]: Odd/even beating-valve woodwind carrier
//!   (Darabundit–Scavone 2025 inspired).
//! - [`PhysicsSculptParams`] / [`apply_physics_sculpt`]: Post-vocoder physical cavity,
//!   radiation, breath-floor, and soft-limiter sculpting with zero-cost `neutral` bypass.
//!
//! Guarantees: zero external crates, zero `unsafe`, zero `unwrap()` on untrusted inputs,
//! strictly finite (`NaN`/`Inf`-free) outputs.

use std::f64::consts::{PI, TAU};

#[inline]
fn sanitize_f32(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

#[inline]
fn sanitize_f64(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// Overflow-safe C∞ softplus hinge: `ln(1 + exp(x))`.
#[inline]
fn softplus_safe(x: f64) -> f64 {
    let x = sanitize_f64(x);
    if x > 36.0 {
        x
    } else if x < -36.0 {
        0.0
    } else {
        x.max(0.0) + (-x.abs()).exp().ln_1p()
    }
}

/// Deterministic zero-dependency SplitMix64 PRNG for noise modulation.
#[derive(Debug, Clone)]
struct PhysRng {
    state: u64,
}

impl PhysRng {
    #[inline]
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample in `[-1.0, 1.0)`.
    #[inline]
    fn next_bipolar(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

/// Paul Kellet 3-pole pink noise filter (`-3 dB/oct`) for organic breath/rosin texture.
#[derive(Debug, Clone)]
struct PinkFilter {
    rng: PhysRng,
    b0: f64,
    b1: f64,
    b2: f64,
}

impl PinkFilter {
    fn new(seed: u64) -> Self {
        Self {
            rng: PhysRng::new(seed),
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
        }
    }

    fn reset(&mut self) {
        self.b0 = 0.0;
        self.b1 = 0.0;
        self.b2 = 0.0;
    }

    #[inline]
    fn next(&mut self) -> f64 {
        let white = self.rng.next_bipolar();
        self.b0 = 0.99765 * self.b0 + white * 0.0990460;
        self.b1 = 0.96300 * self.b1 + white * 0.2965164;
        self.b2 = 0.57000 * self.b2 + white * 1.0526913;
        ((self.b0 + self.b1 + self.b2 + white * 0.1848) * 0.22).clamp(-1.5, 1.5)
    }
}

/// Double-precision Direct Form II Transposed biquad filter.
#[derive(Debug, Clone, Copy)]
struct BiquadF64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Default for BiquadF64 {
    fn default() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }
}

impl BiquadF64 {
    #[inline]
    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn set_peaking(&mut self, fs: f64, fc: f64, q: f64, gain_db: f64) {
        let fs = fs.max(8000.0);
        let fc = fc.clamp(25.0, fs * 0.45);
        let q = q.clamp(0.25, 20.0);
        let gain_db = sanitize_f64(gain_db).clamp(-36.0, 24.0);
        if gain_db.abs() < 1e-6 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = TAU * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;
        let inv = 1.0 / a0.max(1e-12);
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let x = sanitize_f64(x);
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        sanitize_f64(y)
    }

    /// Analytic magnitude response in dB at `freq_hz` for sample rate `fs`.
    fn magnitude_db(&self, fs: f64, freq_hz: f64) -> f64 {
        let fs = fs.max(8000.0);
        let w = TAU * freq_hz.clamp(0.0, fs * 0.5) / fs;
        let c1 = w.cos();
        let s1 = w.sin();
        let c2 = (2.0 * w).cos();
        let s2 = (2.0 * w).sin();
        let num_re = self.b0 + self.b1 * c1 + self.b2 * c2;
        let num_im = -(self.b1 * s1 + self.b2 * s2);
        let den_re = 1.0 + self.a1 * c1 + self.a2 * c2;
        let den_im = -(self.a1 * s1 + self.a2 * s2);
        let num2 = num_re * num_re + num_im * num_im;
        let den2 = (den_re * den_re + den_im * den_im).max(1e-30);
        10.0 * (num2 / den2).max(1e-30).log10()
    }
}

// ============================================================================
// 1. Fant (1985/1995) Zero-Net-Flow Liljencrants-Fant (LF) Glottal Model
// ============================================================================

/// Precomputed exact zero-net-flow Fant (1985/1995) Liljencrants-Fant glottal
/// flow-derivative parameters (`Oq`, `Rk`, `Ra`).
#[derive(Debug, Clone, Copy)]
pub struct LfGlottalParams {
    pub oq: f64,
    pub rk: f64,
    pub ra: f64,
    pub te: f64,
    pub tp: f64,
    pub wg: f64,
    pub alpha: f64,
    pub eps: f64,
    e0: f64,
    e_end: f64,
    denom_r: f64,
    inv_u_max: f64,
    alpha_sq_wg_sq: f64,
}

impl Default for LfGlottalParams {
    fn default() -> Self {
        Self::from_rd(1.0)
    }
}

impl LfGlottalParams {
    /// Solves the implicit LF equations for `(eps, alpha)` given dimensionless
    /// open quotient `oq`, symmetry ratio `rk = (te - tp) / tp`, and return-phase
    /// parameter `ra = ta / T0` so that `∫_0^1 E(t) dt ≈ 0` (typically `< 1e-12`).
    pub fn solve(oq_in: f64, rk_in: f64, ra_in: f64) -> Self {
        let te = sanitize_f64(if oq_in.is_finite() { oq_in } else { 0.60 }).clamp(0.25, 0.90);
        let rk = sanitize_f64(if rk_in.is_finite() { rk_in } else { 0.34 }).clamp(0.15, 0.75);
        let tp = te / (1.0 + rk);
        let tb = (1.0 - te).max(1e-4);
        let ra = sanitize_f64(if ra_in.is_finite() { ra_in } else { 0.038 })
            .clamp(1e-4, 0.85 * tb);
        let ta = ra;

        // 1. Return-phase decay rate eps: 1 - exp(-eps * tb) = eps * ta
        //    Unique positive root strictly bracketed in [e_lo, e_hi].
        let mut e_lo = 1e-8_f64;
        let mut e_hi = (2.0 / ta).max(4.0 / tb);
        let mut eps = (1.0 / ta).clamp(e_lo, e_hi);
        for _ in 0..64 {
            let ex = (-eps * tb).clamp(-700.0, 0.0).exp();
            let f = 1.0 - ex - eps * ta;
            if f.abs() < 1e-14 || (e_hi - e_lo) < 1e-14 * eps.max(1.0) {
                break;
            }
            if f > 0.0 {
                e_lo = eps;
            } else {
                e_hi = eps;
            }
            let df = tb * ex - ta;
            let cand = if df.abs() > 1e-15 {
                eps - f / df
            } else {
                0.5 * (e_lo + e_hi)
            };
            eps = if cand > e_lo && cand < e_hi {
                cand
            } else {
                0.5 * (e_lo + e_hi)
            };
        }
        let e_end = (-eps * tb).clamp(-700.0, 0.0).exp();
        let denom_r = (1.0 - e_end).max(1e-12);
        // Exact integral of return phase: ∫_{te}^{1} -(exp(-eps*(t-te)) - e_end) / denom_r dt
        let a_ret = -((1.0 - e_end) / eps - tb * e_end) / denom_r;

        // 2. Open-phase growth rate alpha: A_open(alpha) + A_ret = 0
        //    Safeguarded Newton + bisection; sin(wg * te) < 0 strictly for rk in [0.15, 0.75].
        let wg = PI / tp;
        let (s_te, c_te) = (wg * te).sin_cos();
        let s_te_safe = if s_te.abs() < 1e-9 { -1e-9 } else { s_te };
        let cot_te = c_te / s_te_safe;
        let g_fn = |a: f64| -> f64 {
            let inv_d = 1.0 / (a * a + wg * wg);
            let exp_neg = (-a * te).clamp(-700.0, 700.0).exp();
            -((a - wg * cot_te) + wg * exp_neg / s_te_safe) * inv_d + a_ret
        };

        let mut lo = -2.0_f64;
        let mut hi = 2.0_f64;
        while g_fn(lo) < 0.0 && lo > -64.0 {
            lo *= 2.0;
        }
        while g_fn(hi) > 0.0 && hi < 64.0 {
            hi *= 2.0;
        }
        let mut alpha = 0.5 * (lo + hi);
        for _ in 0..72 {
            let g = g_fn(alpha);
            if g.abs() < 1e-14 || (hi - lo) < 1e-14 {
                break;
            }
            if g > 0.0 {
                lo = alpha;
            } else {
                hi = alpha;
            }
            let d = alpha * alpha + wg * wg;
            let exp_neg = (-alpha * te).clamp(-700.0, 700.0).exp();
            let num = (alpha - wg * cot_te) + wg * exp_neg / s_te_safe;
            let dnum = 1.0 - wg * te * exp_neg / s_te_safe;
            let dg = -(dnum * d - num * 2.0 * alpha) / (d * d);
            let cand = if dg.abs() > 1e-14 {
                alpha - g / dg
            } else {
                0.5 * (lo + hi)
            };
            alpha = if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
        }

        let e0 = -1.0 / ((alpha * te).clamp(-700.0, 700.0).exp() * s_te_safe);
        let alpha_sq_wg_sq = alpha * alpha + wg * wg;
        let u_max = (e0 * wg * ((alpha * tp).clamp(-700.0, 700.0).exp() + 1.0) / alpha_sq_wg_sq)
            .max(1e-6);

        Self {
            oq: te,
            rk,
            ra,
            te,
            tp,
            wg,
            alpha,
            eps,
            e0,
            e_end,
            denom_r,
            inv_u_max: 1.0 / u_max,
            alpha_sq_wg_sq,
        }
    }

    /// Fant (1995) eq. (14) single-axis `Rd ∈ [0.30, 2.50]` mapping into `(Oq, Rk, Ra)`.
    pub fn from_rd(rd_in: f64) -> Self {
        let rd = sanitize_f64(if rd_in.is_finite() { rd_in } else { 1.0 }).clamp(0.30, 2.50);
        let ra = ((-1.0 + 4.8 * rd) * 0.01).clamp(0.004, 0.16);
        let rk = ((22.4 + 11.8 * rd) * 0.01).clamp(0.22, 0.60);
        let denom_rg = (0.11 * rd / (0.5 + 1.2 * rk) - ra).max(0.005);
        let rg = (rk / (4.0 * denom_rg)).clamp(0.75, 2.2);
        let tp0 = 1.0 / (2.0 * rg);
        let oq = (tp0 * (1.0 + rk)).clamp(0.25, 0.90);
        Self::solve(oq, rk, ra)
    }

    /// Evaluates `(E(t), u_g_norm(t))` at normalized glottal phase `t ∈ [0, 1)`.
    /// `E(t)` is the normalized glottal flow derivative (`E(te) = -1.0`), and
    /// `u_g_norm(t) ∈ [0, 1]` peaks at `1.0` near `t = tp`.
    #[inline]
    pub fn eval(&self, t_in: f64) -> (f64, f64) {
        let t = t_in.rem_euclid(1.0);
        if t < self.te {
            let exp_a = (self.alpha * t).clamp(-700.0, 700.0).exp();
            let (s, c) = (self.wg * t).sin_cos();
            let e = self.e0 * exp_a * s;
            let u = self.e0 * (exp_a * (self.alpha * s - self.wg * c) + self.wg)
                / self.alpha_sq_wg_sq;
            (sanitize_f64(e), sanitize_f64(u * self.inv_u_max).clamp(0.0, 1.0))
        } else {
            let dt = t - self.te;
            let e_exp = (-self.eps * dt).clamp(-700.0, 0.0).exp();
            let e = -(e_exp - self.e_end) / self.denom_r;
            let tb_rem = (1.0 - t).max(0.0);
            let u = ((e_exp - self.e_end) / self.eps - tb_rem * self.e_end) / self.denom_r;
            (sanitize_f64(e), sanitize_f64(u * self.inv_u_max).clamp(0.0, 1.0))
        }
    }

    /// Numerical zero-net-flow residual `∫_0^1 E(t) dt` via composite Simpson rule split at `te`.
    pub fn net_integral(&self) -> f64 {
        let n = 4096usize;
        let h = 1.0 / n as f64;
        let mut s = 0.0;
        for i in 0..n {
            let t0 = i as f64 * h;
            let t1 = t0 + h;
            if t0 < self.te && self.te < t1 {
                let (e0, _) = self.eval(t0);
                let (el, _) = self.eval(self.te - 1e-12);
                let (er, _) = self.eval(self.te + 1e-12);
                let (e1, _) = self.eval(t1);
                s += 0.5 * (e0 + el) * (self.te - t0) + 0.5 * (er + e1) * (t1 - self.te);
            } else {
                let (e0, _) = self.eval(t0);
                let (em, _) = self.eval(0.5 * (t0 + t1));
                let (e1, _) = self.eval(t1);
                s += (e0 + 4.0 * em + e1) * (h / 6.0);
            }
        }
        s
    }
}

/// Phase-coherent Fant LF glottal source with open-phase aspiration modulation
/// (`35%` steady turbulent shear bed + `65%` open-phase modulated).
#[derive(Debug, Clone)]
pub struct LfGlottalSource {
    sample_rate: f64,
    phase: f64,
    params: LfGlottalParams,
    pink: PinkFilter,
    asp_lp_state: f64,
    asp_lp_a: f64,
    asp_hp_x1: f64,
    asp_hp_y1: f64,
    asp_hp_a: f64,
}

impl LfGlottalSource {
    pub fn new(sample_rate: u32, params: LfGlottalParams, seed: u64) -> Self {
        let fs = (sample_rate.max(8000)) as f64;
        Self {
            sample_rate: fs,
            phase: 0.0,
            params,
            pink: PinkFilter::new(seed ^ 0xA5A5_1357_2468_C3C3),
            asp_lp_state: 0.0,
            asp_lp_a: (-TAU * 4200.0 / fs).exp(),
            asp_hp_x1: 0.0,
            asp_hp_y1: 0.0,
            asp_hp_a: (-TAU * 520.0 / fs).exp(),
        }
    }

    pub fn set_params(&mut self, params: LfGlottalParams) {
        self.params = params;
    }

    pub fn params(&self) -> LfGlottalParams {
        self.params
    }

    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.pink.reset();
        self.asp_lp_state = 0.0;
        self.asp_hp_x1 = 0.0;
        self.asp_hp_y1 = 0.0;
    }

    /// Steps one sample, returning `(glottal_pulse, phase_modulated_aspiration)`.
    #[inline]
    pub fn next_components(&mut self, f0_hz: f32, breathiness: f32) -> (f32, f32) {
        let f0 = sanitize_f32(f0_hz).clamp(25.0, (self.sample_rate * 0.25) as f32) as f64;
        let breath = sanitize_f32(breathiness).clamp(0.0, 1.0) as f64;

        let t = self.phase;
        let (e_raw, open_env) = self.params.eval(t);
        self.phase = (self.phase + f0 / self.sample_rate).rem_euclid(1.0);

        // Warm pink pharyngeal air: 520 Hz 1-pole HP -> 4.2 kHz 1-pole viscous LP
        let p_in = self.pink.next();
        let g_hp = 0.5 * (1.0 + self.asp_hp_a);
        let hp = g_hp * (p_in - self.asp_hp_x1) + self.asp_hp_a * self.asp_hp_y1;
        self.asp_hp_x1 = p_in;
        self.asp_hp_y1 = hp;
        self.asp_lp_state = (1.0 - self.asp_lp_a) * hp + self.asp_lp_a * self.asp_lp_state;

        // 35% steady shear bed + 65% glottal open-phase modulation (kills static hiss)
        let asp_mod = 0.35 + 0.65 * open_env;
        let asp = self.asp_lp_state * asp_mod * breath;

        (
            sanitize_f32(e_raw.clamp(-1.5, 1.5) as f32),
            sanitize_f32(asp.clamp(-1.0, 1.0) as f32),
        )
    }

    /// Steps one sample, returning the combined glottal excitation.
    #[inline]
    pub fn next_sample(&mut self, f0_hz: f32, breathiness: f32) -> f32 {
        let (e, asp) = self.next_components(f0_hz, breathiness);
        sanitize_f32((e + asp).clamp(-1.5, 1.5))
    }
}

// ============================================================================
// 2. Dang–Honda (1997) Piriform Fossa Side-Branch Antiformant Notch
// ============================================================================

/// Dang–Honda (1997) hypopharyngeal piriform-fossa side-branch antiformant
/// (`4.3–4.9 kHz`, `Q ≈ 3.7–4.0`, configurable depth `0..-12 dB`).
#[derive(Debug, Clone, Copy)]
pub struct PiriformFossaFilter {
    sample_rate: f64,
    freq_hz: f64,
    q: f64,
    depth_db: f64,
    biquad: BiquadF64,
    bypass: bool,
}

impl PiriformFossaFilter {
    pub fn new(sample_rate: u32, freq_hz: f32, q: f32, depth_db: f32) -> Self {
        let mut f = Self {
            sample_rate: (sample_rate.max(8000)) as f64,
            freq_hz: 4650.0,
            q: 3.8,
            depth_db: 0.0,
            biquad: BiquadF64::default(),
            bypass: true,
        };
        f.set_params(sample_rate, freq_hz, q, depth_db);
        f
    }

    pub fn set_params(&mut self, sample_rate: u32, freq_hz: f32, q: f32, depth_db: f32) {
        let fs = (sample_rate.max(8000)) as f64;
        let fc = (sanitize_f32(freq_hz) as f64).clamp(3200.0, (fs * 0.45).min(6800.0));
        let qv = (sanitize_f32(q) as f64).clamp(0.5, 16.0);
        let db = (sanitize_f32(depth_db) as f64).clamp(-24.0, 0.0);
        self.sample_rate = fs;
        self.freq_hz = fc;
        self.q = qv;
        self.depth_db = db;
        self.bypass = db.abs() < 1e-6;
        if self.bypass {
            self.biquad = BiquadF64::default();
        } else {
            self.biquad.set_peaking(fs, fc, qv, db);
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.biquad.reset();
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let xs = sanitize_f32(x);
        if self.bypass {
            xs
        } else {
            sanitize_f32(self.biquad.process(xs as f64) as f32)
        }
    }

    pub fn process_slice(&mut self, buf: &mut [f32]) {
        if self.bypass {
            for s in buf.iter_mut() {
                *s = sanitize_f32(*s);
            }
            return;
        }
        for s in buf.iter_mut() {
            *s = sanitize_f32(self.biquad.process(sanitize_f32(*s) as f64) as f32);
        }
    }

    /// Analytic filter magnitude response in dB at `freq_hz`.
    pub fn magnitude_db(&self, freq_hz: f64) -> f64 {
        if self.bypass {
            0.0
        } else {
            self.biquad.magnitude_db(self.sample_rate, freq_hz)
        }
    }

    pub fn freq_hz(&self) -> f64 {
        self.freq_hz
    }

    pub fn q(&self) -> f64 {
        self.q
    }

    pub fn depth_db(&self) -> f64 {
        self.depth_db
    }
}

// ============================================================================
// 3. Levine–Schwinger Lip Radiation Filter (+6 dB/oct gentle HF presence)
// ============================================================================

/// Gentle Levine–Schwinger lip-radiation filter (`+6 dB/oct` presence tilt above
/// ~1 kHz, bounded below Nyquist with unity normalization at `1.0 kHz`).
#[derive(Debug, Clone, Copy)]
pub struct LipRadiationFilter {
    sample_rate: f64,
    mix: f64,
    zero_coeff: f64,
    pole_coeff: f64,
    norm_gain: f64,
    x1: f64,
    y1: f64,
}

impl LipRadiationFilter {
    /// Creates a Levine–Schwinger filter with presence blend `mix ∈ [0.0, 1.0]`.
    pub fn new(sample_rate: u32, mix: f32) -> Self {
        let mut f = Self {
            sample_rate: (sample_rate.max(8000)) as f64,
            mix: 0.0,
            zero_coeff: 0.0,
            pole_coeff: 0.0,
            norm_gain: 1.0,
            x1: 0.0,
            y1: 0.0,
        };
        f.set_mix(sample_rate, mix);
        f
    }

    pub fn set_mix(&mut self, sample_rate: u32, mix: f32) {
        let fs = (sample_rate.max(8000)) as f64;
        self.sample_rate = fs;
        self.mix = (sanitize_f32(mix) as f64).clamp(0.0, 1.0);
        // Zero near ~1.1 kHz gives +6 dB/oct upward tilt; gentle pole at ~10 kHz prevents shrill hiss.
        let zero_fc = 1100.0_f64.min(fs * 0.20);
        let pole_fc = 10_000.0_f64.min(fs * 0.42);
        self.zero_coeff = (-TAU * zero_fc / fs).exp();
        self.pole_coeff = (-TAU * pole_fc / fs).exp();
        // Unity magnitude at 1.0 kHz so vocal loudness remains anchored when blending `mix`.
        let w = TAU * 1000.0_f64.min(fs * 0.25) / fs;
        let c = w.cos();
        let s = w.sin();
        let nr = 1.0 - self.zero_coeff * c;
        let ni = self.zero_coeff * s;
        let dr = 1.0 - self.pole_coeff * c;
        let di = self.pole_coeff * s;
        let mag = ((nr * nr + ni * ni) / (dr * dr + di * di).max(1e-18)).sqrt();
        self.norm_gain = (1.0 / mag.max(1e-6)).min(8.0);
    }

    #[inline]
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let xs = sanitize_f32(x);
        if self.mix <= 1e-6 {
            return xs;
        }
        let xd = xs as f64;
        let y_rad = (xd - self.zero_coeff * self.x1) + self.pole_coeff * self.y1;
        self.x1 = xd;
        self.y1 = sanitize_f64(y_rad);
        let rad_norm = self.y1 * self.norm_gain;
        sanitize_f32((xd + self.mix * (rad_norm - xd)) as f32)
    }

    pub fn process_slice(&mut self, buf: &mut [f32]) {
        if self.mix <= 1e-6 {
            for s in buf.iter_mut() {
                *s = sanitize_f32(*s);
            }
            return;
        }
        for s in buf.iter_mut() {
            *s = self.process(*s);
        }
    }

    pub fn mix(&self) -> f64 {
        self.mix
    }
}

// ============================================================================
// 4. Burgers Nonlinear Brass Shock-Wave Steepening Carrier
// ============================================================================

/// Nonlinear brass shock-wave steepening carrier (Hirschberg 1996 / Menguy–Gilbert 2000).
///
/// Solves the implicit inviscid Burgers characteristic map
/// `theta - k_eff * sin(theta) = 2 * pi * phase` (`k_eff < 1`), smoothly morphing a warm
/// *pianissimo* sine (`k = 0`) into a blazing *fortissimo* sawtooth shock spectrum (`k -> 0.92`).
#[derive(Debug, Clone)]
pub struct BurgersBrassCarrier {
    sample_rate: f64,
    phase: f64,
    k_steep: f64,
}

impl BurgersBrassCarrier {
    pub fn new(sample_rate: u32, k_steep: f32) -> Self {
        Self {
            sample_rate: (sample_rate.max(8000)) as f64,
            phase: 0.0,
            k_steep: (sanitize_f32(k_steep) as f64).clamp(0.0, 0.92),
        }
    }

    pub fn set_steepening(&mut self, k_steep: f32) {
        self.k_steep = (sanitize_f32(k_steep) as f64).clamp(0.0, 0.92);
    }

    pub fn reset(&mut self) {
        self.phase = 0.0;
    }

    /// Evaluates one sample at `f0_hz` with shock-steepening parameter `k ∈ [0, 0.92]`.
    #[inline]
    pub fn next_sample(&mut self, f0_hz: f32, k_override: Option<f32>) -> f32 {
        let nyq = 0.5 * self.sample_rate;
        let f0 = sanitize_f32(f0_hz).clamp(20.0, (nyq * 0.8) as f32) as f64;
        let k_req = match k_override {
            Some(k) => (sanitize_f32(k) as f64).clamp(0.0, 0.92),
            None => self.k_steep,
        };
        // Smoothly taper steepening near Nyquist to keep aliasing bounded.
        let alias_guard = (1.0 - f0 / (nyq * 0.75)).clamp(0.15, 1.0);
        let k = k_req * alias_guard;

        let phi = TAU * self.phase;
        self.phase = (self.phase + f0 / self.sample_rate).rem_euclid(1.0);

        if k <= 1e-6 {
            return sanitize_f32(phi.sin() as f32);
        }

        // Exact safeguarded Newton solve for theta - k * sin(theta) = phi
        // Derivative f'(theta) = 1 - k * cos(theta) >= 1 - k >= 0.08 > 0 strictly.
        let mut theta = phi + k * phi.sin();
        for _ in 0..8 {
            let (s, c) = theta.sin_cos();
            let err = theta - k * s - phi;
            if err.abs() < 1e-11 {
                break;
            }
            let deriv = (1.0 - k * c).max(0.05);
            theta -= err / deriv;
        }
        sanitize_f32(theta.sin().clamp(-1.0, 1.0) as f32)
    }
}

// ============================================================================
// 5. Bowed-String Helmholtz + Slip-Phase Rosin Carrier
// ============================================================================

/// Smooth `β`-parameterized bowed-string Helmholtz sawtooth carrier with
/// softplus-hinged slip-phase-modulated rosin noise (`arXiv:2505.18950` inspired).
#[derive(Debug, Clone)]
pub struct BowedHelmholtzCarrier {
    sample_rate: f64,
    phase: f64,
    beta: f64,
    rosin_gain: f64,
    pink: PinkFilter,
    rosin_hp_x1: f64,
    rosin_hp_y1: f64,
    rosin_hp_a: f64,
}

impl BowedHelmholtzCarrier {
    /// Creates a bowed Helmholtz carrier with bow-position ratio `beta ∈ [0.04, 0.45]`
    /// (`~0.06` *sul ponticello*, `~0.12` ordinary, `~0.25` *sul tasto*).
    pub fn new(sample_rate: u32, beta: f32, rosin_gain: f32, seed: u64) -> Self {
        let fs = (sample_rate.max(8000)) as f64;
        Self {
            sample_rate: fs,
            phase: 0.0,
            beta: (sanitize_f32(beta) as f64).clamp(0.04, 0.45),
            rosin_gain: (sanitize_f32(rosin_gain) as f64).clamp(0.0, 0.5),
            pink: PinkFilter::new(seed ^ 0xB0ED_5712_9111_4444),
            rosin_hp_x1: 0.0,
            rosin_hp_y1: 0.0,
            rosin_hp_a: (-TAU * 1800.0 / fs).exp(),
        }
    }

    pub fn set_beta(&mut self, beta: f32) {
        self.beta = (sanitize_f32(beta) as f64).clamp(0.04, 0.45);
    }

    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.pink.reset();
        self.rosin_hp_x1 = 0.0;
        self.rosin_hp_y1 = 0.0;
    }

    /// Evaluates one sample returning `(helmholtz_tone, slip_modulated_rosin)`.
    #[inline]
    pub fn next_components(&mut self, f0_hz: f32, bow_force: f32) -> (f32, f32) {
        let fs = self.sample_rate;
        let f0 = sanitize_f32(f0_hz).clamp(25.0, (fs * 0.25) as f32) as f64;
        let force = sanitize_f32(bow_force).clamp(0.0, 1.0) as f64;

        let t = self.phase;
        self.phase = (self.phase + f0 / fs).rem_euclid(1.0);

        // Analytic bandlimited Helmholtz Fourier series with smooth corner rounding.
        let max_h = ((0.44 * fs) / f0).floor().clamp(1.0, 48.0) as usize;
        let corner_sigma = 8.0 + 22.0 * force;
        let norm = 1.0 / (PI * PI * self.beta * (1.0 - self.beta)).max(1e-4);
        let mut tone = 0.0;
        for k in 1..=max_h {
            let kf = k as f64;
            let gauss = (-(kf * kf) / (2.0 * corner_sigma * corner_sigma)).exp();
            let amp = norm * (kf * PI * self.beta).sin() / (kf * kf) * gauss;
            tone += amp * (TAU * kf * t).sin();
        }
        // Soft normalization into bounded range
        let tone_bounded = (tone * 0.55).tanh();

        // Smooth C∞ softplus-hinged slip-phase envelope centered near t ∈ [1 - beta, 1.0]
        let slip_start = 1.0 - self.beta;
        let width = 0.025;
        let rise = softplus_safe((t - slip_start) / width) - softplus_safe((t - 1.0) / width);
        let slip_env = (rise * width / self.beta.max(0.04)).clamp(0.0, 1.0);

        // High-passed pink rosin micro-scratch modulated by slip-phase velocity
        let p_in = self.pink.next();
        let g_hp = 0.5 * (1.0 + self.rosin_hp_a);
        let hp = g_hp * (p_in - self.rosin_hp_x1) + self.rosin_hp_a * self.rosin_hp_y1;
        self.rosin_hp_x1 = p_in;
        self.rosin_hp_y1 = hp;
        let rosin = hp * (0.20 + 0.80 * slip_env) * self.rosin_gain * (0.35 + 0.65 * force);

        (
            sanitize_f32(tone_bounded as f32),
            sanitize_f32(rosin.clamp(-0.6, 0.6) as f32),
        )
    }

    #[inline]
    pub fn next_sample(&mut self, f0_hz: f32, bow_force: f32) -> f32 {
        let (tone, rosin) = self.next_components(f0_hz, bow_force);
        sanitize_f32((tone + rosin).clamp(-1.0, 1.0))
    }
}

// ============================================================================
// 6. Odd/Even Beating-Valve Woodwind Reed Carrier (Darabundit–Scavone 2025)
// ============================================================================

/// Energy-bounded odd/even beating-valve woodwind carrier
/// (inspired by Darabundit–Scavone 2025 port-Hamiltonian single-reed models).
///
/// - `bore_cylindrical = 1.0`: clarinet chalumeau (strong odd harmonics, suppressed evens)
/// - `bore_cylindrical = 0.0`: saxophone conical bore (full integer harmonic series)
#[derive(Debug, Clone)]
pub struct ReedBeatingCarrier {
    sample_rate: f64,
    phase: f64,
    bore_cylindrical: f64,
    mouth_pressure: f64,
    stiffness: f64,
}

impl ReedBeatingCarrier {
    pub fn new(sample_rate: u32, bore_cylindrical: f32, mouth_pressure: f32, stiffness: f32) -> Self {
        Self {
            sample_rate: (sample_rate.max(8000)) as f64,
            phase: 0.0,
            bore_cylindrical: (sanitize_f32(bore_cylindrical) as f64).clamp(0.0, 1.0),
            mouth_pressure: (sanitize_f32(mouth_pressure) as f64).clamp(0.0, 1.0),
            stiffness: (sanitize_f32(stiffness) as f64).clamp(0.1, 1.0),
        }
    }

    pub fn reset(&mut self) {
        self.phase = 0.0;
    }

    /// Evaluates one bounded beating-reed woodwind sample at `f0_hz`.
    #[inline]
    pub fn next_sample(&mut self, f0_hz: f32) -> f32 {
        let fs = self.sample_rate;
        let f0 = sanitize_f32(f0_hz).clamp(25.0, (fs * 0.25) as f32) as f64;
        let t = self.phase;
        self.phase = (self.phase + f0 / fs).rem_euclid(1.0);

        // Bandlimited bore pressure wave mixing cylindrical (odd-only) vs conical (full series).
        let max_h = ((0.42 * fs) / f0).floor().clamp(1.0, 32.0) as usize;
        let even_scale = 1.0 - 0.92 * self.bore_cylindrical;
        let mut p_bore = 0.0;
        for k in 1..=max_h {
            let kf = k as f64;
            let parity_w = if k % 2 == 0 { even_scale } else { 1.0 };
            let rolloff = 1.0 / (kf.powf(1.25));
            p_bore += parity_w * rolloff * (TAU * kf * t).sin();
        }
        p_bore *= 0.85;

        // Smooth passive beating-valve saturation: reed closes cleanly as delta_p grows.
        let drive = 1.0 + 3.2 * self.mouth_pressure / self.stiffness;
        let dc_bias = 0.18 * (1.0 - self.bore_cylindrical) * self.mouth_pressure;
        let valve_open = (1.0 - 0.5 * (1.0 + (drive * (p_bore - 0.35)).tanh())).clamp(0.0, 1.0);
        let y = (p_bore * (0.65 + 0.55 * valve_open) + dc_bias).tanh() - dc_bias.tanh();
        sanitize_f32(y.clamp(-1.0, 1.0) as f32)
    }
}

// ============================================================================
// 7. Post-Vocoder Physical Acoustics Sculpting Pipeline
// ============================================================================

/// Parameters for [`apply_physics_sculpt`].
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsSculptParams {
    pub preset_name: String,
    pub piriform_hz: f32,
    pub piriform_q: f32,
    pub piriform_db: f32,
    pub lip_air: f32,
    pub breath_floor: f32,
    pub limiter_ceiling: f32,
    pub bypass: bool,
    pub seed: u64,
}

impl Default for PhysicsSculptParams {
    fn default() -> Self {
        Self::neutral()
    }
}

impl PhysicsSculptParams {
    pub fn neutral() -> Self {
        Self {
            preset_name: "neutral".to_string(),
            piriform_hz: 4650.0,
            piriform_q: 3.8,
            piriform_db: 0.0,
            lip_air: 0.0,
            breath_floor: 0.0,
            limiter_ceiling: 0.99,
            bypass: true,
            seed: 42,
        }
    }

    pub fn vocal_silk() -> Self {
        Self {
            preset_name: "vocal_silk".to_string(),
            piriform_hz: 4650.0,
            piriform_q: 3.8,
            piriform_db: -2.8,
            lip_air: 0.0,
            breath_floor: 0.003,
            limiter_ceiling: 0.95,
            bypass: false,
            seed: 42,
        }
    }

    pub fn operatic_ring() -> Self {
        Self {
            preset_name: "operatic_ring".to_string(),
            piriform_hz: 4600.0,
            piriform_q: 4.0,
            piriform_db: -6.0,
            lip_air: 0.0,
            breath_floor: 0.002,
            limiter_ceiling: 0.95,
            bypass: false,
            seed: 42,
        }
    }

    pub fn breathy_intimate() -> Self {
        Self {
            preset_name: "breathy_intimate".to_string(),
            piriform_hz: 4720.0,
            piriform_q: 3.6,
            piriform_db: -2.2,
            lip_air: 0.0,
            breath_floor: 0.008,
            limiter_ceiling: 0.94,
            bypass: false,
            seed: 42,
        }
    }

    /// Parses one of the built-in presets: `vocal_silk`, `operatic_ring`,
    /// `breathy_intimate`, or `neutral`.
    pub fn from_preset(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "vocal_silk" | "silk" => Ok(Self::vocal_silk()),
            "operatic_ring" | "operatic" | "ring" => Ok(Self::operatic_ring()),
            "breathy_intimate" | "breathy" | "intimate" => Ok(Self::breathy_intimate()),
            "neutral" | "off" | "bypass" | "none" => Ok(Self::neutral()),
            other => Err(format!(
                "unknown physics preset {:?} (expected vocal_silk, operatic_ring, breathy_intimate, or neutral)",
                other
            )),
        }
    }

    pub fn clamped(&self) -> Self {
        let piriform_hz = sanitize_f32(self.piriform_hz).clamp(3200.0, 6800.0);
        let piriform_q = sanitize_f32(self.piriform_q).clamp(0.5, 16.0);
        let piriform_db = sanitize_f32(self.piriform_db).clamp(-24.0, 0.0);
        let lip_air = sanitize_f32(self.lip_air).clamp(0.0, 1.0);
        let breath_floor = sanitize_f32(self.breath_floor).clamp(0.0, 0.25);
        let limiter_ceiling = sanitize_f32(self.limiter_ceiling).clamp(0.5, 0.99);
        let bypass = self.bypass
            || (piriform_db.abs() < 1e-6 && lip_air <= 1e-6 && breath_floor <= 1e-6);
        Self {
            preset_name: self.preset_name.clone(),
            piriform_hz,
            piriform_q,
            piriform_db,
            lip_air,
            breath_floor,
            limiter_ceiling,
            bypass,
            seed: self.seed,
        }
    }
}

/// Diagnostic metrics emitted by [`apply_physics_sculpt_with_stats`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PhysicsSculptStats {
    pub peak_before: f32,
    pub peak_after: f32,
    pub rms_before: f32,
    pub rms_after: f32,
    pub sanitized_samples: usize,
    pub bypassed: bool,
}

#[inline]
fn soft_limit(x: f32, ceiling: f32) -> f32 {
    let x = sanitize_f32(x);
    let ceil = ceiling.clamp(0.5, 0.99);
    let knee = ceil * 0.80;
    let ax = x.abs();
    if ax <= knee {
        x
    } else {
        let span = (ceil - knee).max(1e-4);
        let compressed = knee + span * ((ax - knee) / span).tanh();
        x.signum() * compressed.min(ceil)
    }
}

/// Applies physical cavity sculpting (Dang–Honda piriform fossa notch + optional
/// Levine–Schwinger lip radiation + envelope-following catch-breath air floor +
/// smooth soft limiter) in place.
///
/// When `params` is `neutral` (bypass active), samples are left bit-exact unchanged.
pub fn apply_physics_sculpt(
    samples: &mut [f32],
    sample_rate: u32,
    params: &PhysicsSculptParams,
) {
    let _ = apply_physics_sculpt_with_stats(samples, sample_rate, params);
}

/// Same as [`apply_physics_sculpt`], returning pre/post RMS, peak, and sanitization metrics.
pub fn apply_physics_sculpt_with_stats(
    samples: &mut [f32],
    sample_rate: u32,
    params: &PhysicsSculptParams,
) -> PhysicsSculptStats {
    let p = params.clamped();
    let mut stats = PhysicsSculptStats {
        bypassed: p.bypass,
        ..PhysicsSculptStats::default()
    };
    if samples.is_empty() {
        return stats;
    }

    let mut sum_sq_before = 0.0_f64;
    for &s in samples.iter() {
        if s.is_finite() {
            let a = s.abs();
            if a > stats.peak_before {
                stats.peak_before = a;
            }
            sum_sq_before += (s as f64) * (s as f64);
        }
    }
    stats.rms_before = (sum_sq_before / samples.len() as f64).sqrt() as f32;

    if p.bypass {
        stats.peak_after = stats.peak_before;
        stats.rms_after = stats.rms_before;
        return stats;
    }

    let fs = (sample_rate.max(8000)) as f64;
    let mut piriform = PiriformFossaFilter::new(sample_rate, p.piriform_hz, p.piriform_q, p.piriform_db);
    let mut lip = LipRadiationFilter::new(sample_rate, p.lip_air);

    // Envelope-following warm air floor (only breathes when signal is active).
    let mut air_pink = PinkFilter::new(p.seed ^ 0x5EED_CAFE_B00B_1234);
    let env_att = (-1.0 / (0.008 * fs)).exp();
    let env_rel = (-1.0 / (0.095 * fs)).exp();
    let air_hp_a = (-TAU * 900.0 / fs).exp();
    let air_lp_a = (-TAU * 7500.0 / fs).exp();
    let mut env = 0.0_f64;
    let mut air_hp_x1 = 0.0_f64;
    let mut air_hp_y1 = 0.0_f64;
    let mut air_lp = 0.0_f64;

    let mut sum_sq_after = 0.0_f64;
    for s in samples.iter_mut() {
        let mut x = if s.is_finite() {
            *s
        } else {
            stats.sanitized_samples += 1;
            0.0
        };

        // 1. Piriform fossa cavity shadow antiformant (4.3–4.9 kHz)
        x = piriform.process(x);

        // 2. Optional gentle Levine–Schwinger lip radiation presence balance
        x = lip.process(x);

        // 3. Envelope-following natural catch-breath air floor
        if p.breath_floor > 1e-6 {
            let ax = (x as f64).abs();
            let coef = if ax > env { env_att } else { env_rel };
            env = coef * env + (1.0 - coef) * ax;
            let raw_p = air_pink.next();
            let g_hp = 0.5 * (1.0 + air_hp_a);
            let hp = g_hp * (raw_p - air_hp_x1) + air_hp_a * air_hp_y1;
            air_hp_x1 = raw_p;
            air_hp_y1 = hp;
            air_lp = (1.0 - air_lp_a) * hp + air_lp_a * air_lp;
            // Smooth active-envelope gate so silent tails stay whisper-clean
            let gate = (env / (env + 0.015)).clamp(0.0, 1.0);
            x += (air_lp * (p.breath_floor as f64) * env * gate * 1.8) as f32;
        }

        // 4. Smooth soft limiter (zero harsh clipping, strictly finite)
        let out = soft_limit(x, p.limiter_ceiling);
        *s = out;

        let a = out.abs();
        if a > stats.peak_after {
            stats.peak_after = a;
        }
        sum_sq_after += (out as f64) * (out as f64);
    }
    stats.rms_after = (sum_sq_after / samples.len() as f64).sqrt() as f32;
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Single-bin DFT power in dB for measuring filter/carrier spectral behavior.
    fn tone_rms_db(buf: &[f32], sample_rate: u32, freq_hz: f64) -> f64 {
        let n = buf.len();
        if n == 0 {
            return -120.0;
        }
        let fs = sample_rate as f64;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (i, &s) in buf.iter().enumerate() {
            let w = TAU * freq_hz * (i as f64) / fs;
            re += (s as f64) * w.cos();
            im -= (s as f64) * w.sin();
        }
        let amp = 2.0 * (re * re + im * im).sqrt() / (n as f64);
        20.0 * amp.max(1e-12).log10()
    }

    fn spectral_centroid_hz(buf: &[f32], sample_rate: u32, f0_hz: f64, max_h: usize) -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for h in 1..=max_h {
            let f = h as f64 * f0_hz;
            if f >= sample_rate as f64 * 0.45 {
                break;
            }
            let db = tone_rms_db(buf, sample_rate, f);
            let lin = 10.0_f64.powf(db / 20.0);
            num += f * lin;
            den += lin;
        }
        if den > 1e-12 {
            num / den
        } else {
            0.0
        }
    }

    #[test]
    fn test_lf_zero_net_flow_across_voice_registers() {
        // (label, Oq, Rk, Ra) spanning bass/pressed, tenor/modal, soprano/breathy
        let cases = [
            ("bass_pressed", 0.42, 0.24, 0.012),
            ("baritone_modal", 0.56, 0.34, 0.032),
            ("tenor_ring", 0.60, 0.36, 0.025),
            ("alto_warm", 0.66, 0.40, 0.048),
            ("soprano_head", 0.72, 0.44, 0.068),
            ("breathy_whisper", 0.80, 0.52, 0.095),
        ];
        for (label, oq, rk, ra) in cases {
            let p = LfGlottalParams::solve(oq, rk, ra);
            let err = p.net_integral().abs();
            assert!(
                err < 1e-8,
                "LF zero-net-flow residual too large for {label} (oq={oq}, rk={rk}, ra={ra}): {err:.3e}"
            );
            assert!(p.alpha.is_finite() && p.eps.is_finite());
        }

        // Also test Fant (1995) Rd sweep
        for rd in [0.35, 0.6, 1.0, 1.5, 2.0, 2.4] {
            let p = LfGlottalParams::from_rd(rd);
            let err = p.net_integral().abs();
            assert!(err < 1e-8, "LF from_rd({rd}) net integral = {err:.3e}");
        }

        // Verify phase-coherent LfGlottalSource outputs stay finite & bounded
        let mut src = LfGlottalSource::new(48_000, LfGlottalParams::from_rd(1.1), 7);
        for _ in 0..4800 {
            let (e, asp) = src.next_components(220.0, 0.35);
            assert!(e.is_finite() && asp.is_finite());
            assert!(e.abs() <= 1.5 && asp.abs() <= 1.0);
        }
    }

    #[test]
    fn test_piriform_fossa_filter_attenuation_and_passband() {
        let sr = 48_000u32;
        for target_db in [-4.0_f32, -6.0, -10.5, -12.0] {
            let mut pf = PiriformFossaFilter::new(sr, 4600.0, 3.8, target_db);
            let resp_4600 = pf.magnitude_db(4600.0);
            let resp_1000 = pf.magnitude_db(1000.0);
            assert!(
                (resp_4600 - target_db as f64).abs() < 0.25,
                "piriform 4.6 kHz analytic response {resp_4600:.2} dB vs target {target_db:.2} dB"
            );
            assert!(
                resp_1000.abs() < 0.5,
                "piriform 1.0 kHz passband drift {resp_1000:.2} dB exceeds ±0.5 dB"
            );

            // Time-domain sine check at 4600 Hz and 1000 Hz
            let n = 4800usize;
            let mut s46: Vec<f32> = (0..n)
                .map(|i| (TAU * 4600.0 * i as f64 / sr as f64).sin() as f32 * 0.5)
                .collect();
            let mut s10: Vec<f32> = (0..n)
                .map(|i| (TAU * 1000.0 * i as f64 / sr as f64).sin() as f32 * 0.5)
                .collect();
            pf.reset();
            pf.process_slice(&mut s46);
            pf.reset();
            pf.process_slice(&mut s10);
            let expected_in_db = 20.0 * 0.5_f64.log10();
            let att_46 = tone_rms_db(&s46[1200..], sr, 4600.0) - expected_in_db;
            let att_10 = tone_rms_db(&s10[1200..], sr, 1000.0) - expected_in_db;
            assert!(
                (att_46 - target_db as f64).abs() < 0.5,
                "piriform time-domain 4.6 kHz gain {att_46:.2} dB vs target {target_db:.2} dB"
            );
            assert!(
                att_10.abs() < 0.5,
                "piriform time-domain 1.0 kHz gain {att_10:.2} dB exceeds ±0.5 dB"
            );
        }
    }

    #[test]
    fn test_instrument_carriers_finite_bounded_and_distinct() {
        let sr = 48_000u32;
        let n = 4800usize;
        let f0 = 220.0_f32;

        // 1. Burgers brass steepening: higher k => strictly higher spectral centroid!
        let mut b_soft = BurgersBrassCarrier::new(sr, 0.0);
        let mut b_mid = BurgersBrassCarrier::new(sr, 0.45);
        let mut b_ff = BurgersBrassCarrier::new(sr, 0.85);
        let w_soft: Vec<f32> = (0..n).map(|_| b_soft.next_sample(f0, None)).collect();
        let w_mid: Vec<f32> = (0..n).map(|_| b_mid.next_sample(f0, None)).collect();
        let w_ff: Vec<f32> = (0..n).map(|_| b_ff.next_sample(f0, None)).collect();
        for w in [&w_soft, &w_mid, &w_ff] {
            assert!(w.iter().all(|&s| s.is_finite() && s.abs() <= 1.0));
        }
        let c_soft = spectral_centroid_hz(&w_soft, sr, f0 as f64, 16);
        let c_mid = spectral_centroid_hz(&w_mid, sr, f0 as f64, 16);
        let c_ff = spectral_centroid_hz(&w_ff, sr, f0 as f64, 16);
        assert!(
            c_soft < c_mid && c_mid < c_ff,
            "Burgers brass centroid must increase with k: soft={c_soft:.1} Hz, mid={c_mid:.1} Hz, ff={c_ff:.1} Hz"
        );

        // 2. Bowed Helmholtz: sul ponticello (beta=0.06) brighter than sul tasto (beta=0.25)
        let mut bow_tasto = BowedHelmholtzCarrier::new(sr, 0.25, 0.08, 11);
        let mut bow_pont = BowedHelmholtzCarrier::new(sr, 0.06, 0.08, 11);
        let wt: Vec<f32> = (0..n).map(|_| bow_tasto.next_sample(f0, 0.7)).collect();
        let wp: Vec<f32> = (0..n).map(|_| bow_pont.next_sample(f0, 0.7)).collect();
        assert!(wt.iter().all(|&s| s.is_finite() && s.abs() <= 1.0));
        assert!(wp.iter().all(|&s| s.is_finite() && s.abs() <= 1.0));
        let c_tasto = spectral_centroid_hz(&wt, sr, f0 as f64, 20);
        let c_pont = spectral_centroid_hz(&wp, sr, f0 as f64, 20);
        assert!(
            c_pont > c_tasto,
            "sul ponticello ({c_pont:.1} Hz) must be brighter than sul tasto ({c_tasto:.1} Hz)"
        );

        // 3. Reed beating carrier: clarinet (cylindrical) suppresses H2 vs saxophone (conical)
        let mut clarinet = ReedBeatingCarrier::new(sr, 1.0, 0.45, 0.65);
        let mut sax = ReedBeatingCarrier::new(sr, 0.0, 0.45, 0.65);
        let wc: Vec<f32> = (0..n).map(|_| clarinet.next_sample(f0)).collect();
        let ws: Vec<f32> = (0..n).map(|_| sax.next_sample(f0)).collect();
        assert!(wc.iter().all(|&s| s.is_finite() && s.abs() <= 1.0));
        assert!(ws.iter().all(|&s| s.is_finite() && s.abs() <= 1.0));
        let h2_minus_h1_clar = tone_rms_db(&wc, sr, 2.0 * f0 as f64) - tone_rms_db(&wc, sr, f0 as f64);
        let h2_minus_h1_sax = tone_rms_db(&ws, sr, 2.0 * f0 as f64) - tone_rms_db(&ws, sr, f0 as f64);
        assert!(
            h2_minus_h1_clar + 3.0 < h2_minus_h1_sax,
            "clarinet H2/H1 ({h2_minus_h1_clar:.2} dB) must be significantly below sax ({h2_minus_h1_sax:.2} dB)"
        );
    }

    #[test]
    fn test_apply_physics_sculpt_neutral_and_operatic_ring() {
        let sr = 48_000u32;
        let n = 4800usize;
        let orig: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                (0.28 * (TAU * 3000.0 * t).sin() + 0.28 * (TAU * 4600.0 * t).sin()) as f32
            })
            .collect();

        // 1. Neutral preset must be exact bypass (< 1e-6)
        let mut neutral_buf = orig.clone();
        let neutral = PhysicsSculptParams::from_preset("neutral").unwrap_or_default();
        assert!(neutral.bypass);
        let st_n = apply_physics_sculpt_with_stats(&mut neutral_buf, sr, &neutral);
        assert!(st_n.bypassed);
        let max_diff = orig
            .iter()
            .zip(neutral_buf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "neutral bypass max_abs_diff = {max_diff} (expected < 1e-6)"
        );

        // 2. operatic_ring reduces 4.6 kHz relative to 3.0 kHz
        let mut op_buf = orig.clone();
        let op = PhysicsSculptParams::from_preset("operatic_ring").unwrap_or_default();
        apply_physics_sculpt(&mut op_buf, sr, &op);
        assert!(op_buf.iter().all(|&s| s.is_finite() && s.abs() <= op.limiter_ceiling + 1e-5));
        let rel_before = tone_rms_db(&orig[1200..], sr, 4600.0) - tone_rms_db(&orig[1200..], sr, 3000.0);
        let rel_after = tone_rms_db(&op_buf[1200..], sr, 4600.0) - tone_rms_db(&op_buf[1200..], sr, 3000.0);
        assert!(
            rel_after < rel_before - 5.0,
            "operatic_ring must cut 4.6 kHz vs 3.0 kHz: before={rel_before:.2} dB, after={rel_after:.2} dB"
        );

        // 3. NaN/Inf/hot-peak sanitization with zero clipping
        let mut dirty = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3.5, -4.2, 0.2, -0.2];
        let silk = PhysicsSculptParams::from_preset("vocal_silk").unwrap_or_default();
        let st_d = apply_physics_sculpt_with_stats(&mut dirty, sr, &silk);
        assert_eq!(st_d.sanitized_samples, 3);
        assert!(dirty.iter().all(|&s| s.is_finite() && s.abs() <= silk.limiter_ceiling + 1e-5));
    }

    #[test]
    fn test_vocal_presets_zero_double_lip_radiation_screech() {
        // Reference-synth and mic-trained neural vocoder outputs already contain natural lip radiation.
        // Stacking LipRadiationFilter on top caused +12.2 dB HF screech on operatic_ring.
        let sr = 48_000u32;
        let n = 4800usize;
        let hi_tone: Vec<f32> = (0..n)
            .map(|i| 0.25 * (TAU * 12_000.0 * i as f64 / sr as f64).sin() as f32)
            .collect();
        let in_db = tone_rms_db(&hi_tone[1200..], sr, 12_000.0);

        for name in ["vocal_silk", "operatic_ring", "breathy_intimate"] {
            let p = PhysicsSculptParams::from_preset(name).unwrap();
            assert!(
                p.lip_air <= 1e-6,
                "vocal preset {name} must not double-apply LipRadiationFilter (lip_air={})",
                p.lip_air
            );
            assert!(
                p.breath_floor <= 0.01,
                "vocal preset {name} breath_floor={} risks WHITE_HISS_OVERSHOOT",
                p.breath_floor
            );
            let mut buf = hi_tone.clone();
            apply_physics_sculpt(&mut buf, sr, &p);
            let out_db = tone_rms_db(&buf[1200..], sr, 12_000.0);
            assert!(
                out_db - in_db <= 1.0,
                "vocal preset {name} boosted 12 kHz by {:+.2} dB (must stay <= +1.0 dB)",
                out_db - in_db
            );
        }
    }
}
