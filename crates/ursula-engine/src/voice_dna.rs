//! Ursula unified `URSDNA1` NPC VoiceDNA identity container, pure-Rust 1-sample
//! acoustic timbre encoder, persistent vocal physiology state, Foreplay-exact
//! `0..=14` lip-sync viseme timeline emitter, and zero-dependency `URSSPK01`
//! (`EcapaTinyMLX`) FP16 binary loader.
//!
//! Zero external crates and zero panicking `unwrap()`/`expect()` on untrusted
//! input. Anchor projection derives directly from the single authoritative
//! `crate::shell::VOICE_ANCHORS_22` table.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs;
use std::path::Path;

use crate::f16::f16_to_f32;
use crate::osing::sha256 as osing_sha256;
use crate::shell::VOICE_ANCHORS_22;

// ---------------------------------------------------------------------------
// Public constants
// ---------------------------------------------------------------------------

/// Magic header bytes for the self-verifying `URSDNA1` binary container.
pub const URSDNA1_MAGIC: &[u8; 8] = b"URSDNA1\0";

/// Binary format version for `URSDNA1`.
pub const URSDNA1_VERSION: u32 = 1;

/// Dimensionality of the L2-normalized timbre embedding vector.
pub const VOICE_DNA_DIM: usize = 256;

/// Maximum UTF-8 byte length permitted for `VoiceDNA::name` inside `URSDNA1`.
pub const URSDNA1_MAX_NAME_BYTES: usize = 64;

/// Number of Ursula voice anchor prototypes in the projection manifold (`0..=21`).
pub const URSULA_ANCHOR_COUNT: usize = 22;

const URSDNA1_HEADER_BYTES: usize = 8 + 4 + 4 + 4; // magic + version + flags + payload_len
const URSDNA1_NAME_LEN_BYTES: usize = 2;
// 22 f32 fields (3 f0 + 3 spec + 4 timbre + 1 rate + 4 blend_w + 7 phys) + 5 u32 (closest + 4 blend_ids)
const URSDNA1_FIXED_SCALAR_BYTES: usize = (22 + 5) * 4;
const URSDNA1_EMBEDDING_BYTES: usize = VOICE_DNA_DIM * 4;
const URSDNA1_SHA256_BYTES: usize = 32;

/// Minimum byte length of a valid `URSDNA1` container (empty name).
pub const URSDNA1_MIN_BYTES: usize = URSDNA1_HEADER_BYTES
    + URSDNA1_NAME_LEN_BYTES
    + URSDNA1_FIXED_SCALAR_BYTES
    + URSDNA1_EMBEDDING_BYTES
    + URSDNA1_SHA256_BYTES;

/// Maximum byte length of a valid `URSDNA1` container (64-byte name).
pub const URSDNA1_MAX_BYTES: usize = URSDNA1_MIN_BYTES + URSDNA1_MAX_NAME_BYTES;

// ---------------------------------------------------------------------------
// Minimal FIPS 180-4 SHA-256 (pure Rust, zero dependencies)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[inline]
fn sha256_compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, chunk) in block.chunks_exact(4).enumerate() {
        w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let mut block = [0u8; 64];
        block.copy_from_slice(chunk);
        sha256_compress_block(&mut state, &block);
    }

    let rem = chunks.remainder();
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    if rem.len() >= 56 {
        sha256_compress_block(&mut state, &tail);
        tail = [0u8; 64];
    }
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress_block(&mut state, &tail);

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

#[inline]
fn clamp_unit(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_pos(x: f32) -> f32 {
    if x.is_finite() && x > 0.0 {
        x
    } else {
        0.0
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], off: &mut usize) -> Result<u16, String> {
    let end = off.checked_add(2).ok_or_else(|| "offset overflow".to_string())?;
    let slice = bytes
        .get(*off..end)
        .ok_or_else(|| "truncated u16 field".to_string())?;
    *off = end;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: &mut usize) -> Result<u32, String> {
    let end = off.checked_add(4).ok_or_else(|| "offset overflow".to_string())?;
    let slice = bytes
        .get(*off..end)
        .ok_or_else(|| "truncated u32 field".to_string())?;
    *off = end;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_f32_le_finite(bytes: &[u8], off: &mut usize, label: &str) -> Result<f32, String> {
    let bits = read_u32_le(bytes, off)?;
    let v = f32::from_bits(bits);
    if !v.is_finite() {
        return Err(format!("non-finite float in field '{label}'"));
    }
    Ok(v)
}

#[inline]
fn push_f32_le(buf: &mut Vec<u8>, v: f32) {
    let safe = if v.is_finite() { v } else { 0.0 };
    buf.extend_from_slice(&safe.to_le_bytes());
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn json_escape(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[inline]
fn fmt_f32(v: f32, digits: usize) -> String {
    let safe = if v.is_finite() { v } else { 0.0 };
    format!("{safe:.digits$}")
}

fn l2_norm(v: &[f32]) -> f32 {
    let mut sum = 0.0_f64;
    for &x in v {
        if x.is_finite() {
            let d = x as f64;
            sum += d * d;
        }
    }
    sum.sqrt() as f32
}

fn normalize_embedding(v: &mut [f32; VOICE_DNA_DIM]) {
    let n = l2_norm(v);
    if n > 1e-8 && n.is_finite() {
        let inv = 1.0 / n;
        for x in v.iter_mut() {
            *x = if x.is_finite() { *x * inv } else { 0.0 };
        }
    } else {
        *v = [0.0; VOICE_DNA_DIM];
        v[0] = 1.0;
    }
}

fn slerp_embeddings(
    a: &[f32; VOICE_DNA_DIM],
    b: &[f32; VOICE_DNA_DIM],
    t: f32,
) -> [f32; VOICE_DNA_DIM] {
    let mut dot = 0.0_f64;
    for i in 0..VOICE_DNA_DIM {
        dot += (a[i] as f64) * (b[i] as f64);
    }
    let dot = dot.clamp(-1.0, 1.0);
    let mut out = [0.0_f32; VOICE_DNA_DIM];

    if dot.abs() > 0.9995 || dot < -0.99 {
        let t64 = t as f64;
        let s = 1.0 - t64;
        for i in 0..VOICE_DNA_DIM {
            out[i] = (s * (a[i] as f64) + t64 * (b[i] as f64)) as f32;
        }
    } else {
        let theta = dot.acos();
        let sin_theta = theta.sin();
        if sin_theta.abs() < 1e-8 {
            out = *a;
        } else {
            let wa = ((1.0 - t as f64) * theta).sin() / sin_theta;
            let wb = ((t as f64) * theta).sin() / sin_theta;
            for i in 0..VOICE_DNA_DIM {
                out[i] = (wa * (a[i] as f64) + wb * (b[i] as f64)) as f32;
            }
        }
    }

    normalize_embedding(&mut out);
    out
}

// ---------------------------------------------------------------------------
// VocalPhysiology (persistent simulation life state)
// ---------------------------------------------------------------------------

/// Mutable vocal physiology state evolving across game simulation ticks.
#[derive(Clone, Debug, PartialEq)]
pub struct VocalPhysiology {
    /// Biological age in years (clamped to `6.0..=110.0`).
    pub age_years: f32,
    /// Accumulated vocal fatigue (`0.0..=1.0`).
    pub fatigue: f32,
    /// Throat hydration level (`0.0..=1.0`, default `0.8`).
    pub hydration: f32,
    /// Combat/panic/sprinting adrenaline (`0.0..=1.0`).
    pub adrenaline: f32,
    /// Wound strain / physical pain (`0.0..=1.0`).
    pub injury: f32,
    /// Alcohol/tavern intoxication slur and jitter (`0.0..=1.0`).
    pub intoxication: f32,
    /// Vocal-fold irritation / persistent hoarseness (`0.0..=1.0`).
    pub hoarseness: f32,
}

impl Default for VocalPhysiology {
    fn default() -> Self {
        Self {
            age_years: 30.0,
            fatigue: 0.0,
            hydration: 0.8,
            adrenaline: 0.0,
            injury: 0.0,
            intoxication: 0.0,
            hoarseness: 0.0,
        }
    }
}

impl VocalPhysiology {
    /// Returns a clamped copy obeying all physiological domain bounds.
    #[must_use]
    pub fn clamped(&self) -> Self {
        Self {
            age_years: if self.age_years.is_finite() {
                self.age_years.clamp(6.0, 110.0)
            } else {
                30.0
            },
            fatigue: clamp_unit(self.fatigue),
            hydration: clamp_unit(self.hydration),
            adrenaline: clamp_unit(self.adrenaline),
            injury: clamp_unit(self.injury),
            intoxication: clamp_unit(self.intoxication),
            hoarseness: clamp_unit(self.hoarseness),
        }
    }

    /// Simulates shouting for `seconds`, increasing fatigue, hoarseness, and adrenaline.
    pub fn apply_event_shout(&mut self, seconds: f32) {
        let s = sanitize_pos(seconds);
        let dry_mult = 1.0 + 0.6 * (1.0 - clamp_unit(self.hydration));
        self.fatigue = clamp_unit(self.fatigue + 0.032 * s);
        self.hoarseness = clamp_unit(self.hoarseness + 0.045 * s * dry_mult);
        self.adrenaline = clamp_unit(self.adrenaline + 0.08 * s);
        self.hydration = clamp_unit(self.hydration - 0.015 * s);
    }

    /// Simulates forced stage-whispering for `seconds`, causing mild fold strain.
    pub fn apply_event_whisper(&mut self, seconds: f32) {
        let s = sanitize_pos(seconds);
        self.fatigue = clamp_unit(self.fatigue + 0.008 * s);
        self.hoarseness = clamp_unit(self.hoarseness + 0.012 * s);
        self.hydration = clamp_unit(self.hydration - 0.004 * s);
    }

    /// Simulates restful sleep or quiet downtime in `hours`.
    pub fn apply_rest(&mut self, hours: f32) {
        let h = sanitize_pos(hours);
        self.fatigue = clamp_unit(self.fatigue - 0.18 * h);
        self.hoarseness = clamp_unit(self.hoarseness - 0.12 * h);
        self.adrenaline = clamp_unit(self.adrenaline - 0.45 * h);
        self.intoxication = clamp_unit(self.intoxication - 0.16 * h);
        self.injury = clamp_unit(self.injury - 0.04 * h);
    }

    /// Hydrates the throat, soothing mild hoarseness.
    pub fn apply_drink_water(&mut self, amount: f32) {
        let a = sanitize_pos(amount);
        self.hydration = clamp_unit(self.hydration + 0.35 * a);
        self.hoarseness = clamp_unit(self.hoarseness - 0.08 * a);
        self.intoxication = clamp_unit(self.intoxication - 0.05 * a);
    }

    /// Consumes ale/alcohol, raising intoxication while slightly drying the throat.
    pub fn apply_drink_ale(&mut self, amount: f32) {
        let a = sanitize_pos(amount);
        self.intoxication = clamp_unit(self.intoxication + 0.28 * a);
        self.hydration = clamp_unit(self.hydration - 0.06 * a);
        self.adrenaline = clamp_unit(self.adrenaline - 0.08 * a);
        self.fatigue = clamp_unit(self.fatigue + 0.03 * a);
    }

    /// Advances biological age by `years`, clamped to `6.0..=110.0`.
    pub fn apply_age_years(&mut self, years: f32) {
        let cur = if self.age_years.is_finite() {
            self.age_years
        } else {
            30.0
        };
        let dy = if years.is_finite() { years } else { 0.0 };
        self.age_years = (cur + dy).clamp(6.0, 110.0);
        if dy > 0.0 && self.age_years > 60.0 {
            let elder_factor = ((self.age_years - 60.0) / 50.0).clamp(0.0, 1.0);
            self.hoarseness = clamp_unit(self.hoarseness.max(0.18 * elder_factor));
        }
    }

    /// Linearly interpolates two physiological states.
    #[must_use]
    pub fn blend(&self, other: &Self, t: f32) -> Self {
        let u = clamp_unit(t);
        let s = 1.0 - u;
        Self {
            age_years: s * self.age_years + u * other.age_years,
            fatigue: s * self.fatigue + u * other.fatigue,
            hydration: s * self.hydration + u * other.hydration,
            adrenaline: s * self.adrenaline + u * other.adrenaline,
            injury: s * self.injury + u * other.injury,
            intoxication: s * self.intoxication + u * other.intoxication,
            hoarseness: s * self.hoarseness + u * other.hoarseness,
        }
        .clamped()
    }

    /// Projects persistent physiology into Ursula synth slider deltas:
    /// `(breath_delta, tension_delta, fry_delta, pace_mul, pitch_drift_st)`.
    #[must_use]
    pub fn to_slider_deltas(&self) -> (f32, f32, f32, f32, f32) {
        let p = self.clamped();
        let dryness = 1.0 - p.hydration;
        let youth = ((22.0 - p.age_years) / 16.0).clamp(0.0, 1.0);
        let elder = ((p.age_years - 45.0) / 65.0).clamp(0.0, 1.0);

        let breath_delta = (0.35 * p.fatigue
            + 0.45 * p.hoarseness
            + 0.25 * dryness
            + 0.25 * p.injury
            + 0.12 * elder)
            .clamp(-1.0, 1.0);

        let tension_delta = (0.55 * p.adrenaline + 0.35 * p.injury + 0.15 * p.fatigue
            - 0.30 * p.intoxication
            - 0.12 * elder)
            .clamp(-1.0, 1.0);

        let fry_delta = (0.55 * p.hoarseness + 0.25 * dryness + 0.20 * p.fatigue + 0.18 * elder)
            .clamp(-1.0, 1.0);

        let pace_mul = (1.0 + 0.24 * p.adrenaline
            - 0.18 * p.fatigue
            - 0.26 * p.intoxication
            - 0.14 * p.injury
            - 0.16 * elder
            + 0.08 * youth)
            .clamp(0.55, 1.45);

        let pitch_drift_st = (3.8 * youth - 2.6 * elder + 1.6 * p.adrenaline + 0.9 * p.injury
            - 1.4 * p.hoarseness
            - 0.8 * p.fatigue
            - 0.6 * p.intoxication)
            .clamp(-12.0, 12.0);

        (breath_delta, tension_delta, fry_delta, pace_mul, pitch_drift_st)
    }

    fn validate(&self) -> Result<(), String> {
        if !(6.0..=110.0).contains(&self.age_years) {
            return Err(format!("age_years out of bounds: {}", self.age_years));
        }
        for (label, v) in [
            ("fatigue", self.fatigue),
            ("hydration", self.hydration),
            ("adrenaline", self.adrenaline),
            ("injury", self.injury),
            ("intoxication", self.intoxication),
            ("hoarseness", self.hoarseness),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("physiology.{label} out of bounds [0, 1]: {v}"));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// VoiceDNA container & URSDNA1 serialization
// ---------------------------------------------------------------------------

/// Unified `URSDNA1` NPC vocal identity descriptor and acoustic timbre embedding.
#[derive(Clone, Debug, PartialEq)]
pub struct VoiceDNA {
    /// Human-readable voice identity name (max 64 UTF-8 bytes in `URSDNA1`).
    pub name: String,
    pub f0_median_hz: f32,
    pub f0_min_hz: f32,
    pub f0_max_hz: f32,
    pub spectral_tilt_db_oct: f32,
    pub centroid_hz: f32,
    pub zcr_mean: f32,
    pub breathiness: f32,
    pub brightness: f32,
    pub grit: f32,
    pub chest_weight: f32,
    pub speaking_rate_syl_s: f32,
    pub closest_singer_id: u32,
    pub blend_ids: [u32; 4],
    pub blend_weights: [f32; 4],
    pub embedding: [f32; VOICE_DNA_DIM],
    pub physiology: VocalPhysiology,
}

impl VoiceDNA {
    /// Serializes this `VoiceDNA` into a self-verifying `URSDNA1` binary container
    /// with a trailing 32-byte FIPS 180-4 SHA-256 checksum.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let name_trunc = truncate_utf8(&self.name, URSDNA1_MAX_NAME_BYTES);
        let name_bytes = name_trunc.as_bytes();
        let payload_len =
            URSDNA1_NAME_LEN_BYTES + name_bytes.len() + URSDNA1_FIXED_SCALAR_BYTES + URSDNA1_EMBEDDING_BYTES;

        let mut buf = Vec::with_capacity(
            URSDNA1_HEADER_BYTES + payload_len + URSDNA1_SHA256_BYTES,
        );

        // Header
        buf.extend_from_slice(URSDNA1_MAGIC);
        buf.extend_from_slice(&URSDNA1_VERSION.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // flags = 0
        buf.extend_from_slice(&(payload_len as u32).to_le_bytes());

        // Name
        buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(name_bytes);

        // Acoustic scalars
        push_f32_le(&mut buf, self.f0_median_hz);
        push_f32_le(&mut buf, self.f0_min_hz);
        push_f32_le(&mut buf, self.f0_max_hz);
        push_f32_le(&mut buf, self.spectral_tilt_db_oct);
        push_f32_le(&mut buf, self.centroid_hz);
        push_f32_le(&mut buf, self.zcr_mean);
        push_f32_le(&mut buf, self.breathiness);
        push_f32_le(&mut buf, self.brightness);
        push_f32_le(&mut buf, self.grit);
        push_f32_le(&mut buf, self.chest_weight);
        push_f32_le(&mut buf, self.speaking_rate_syl_s);

        // Ursula anchor manifold projection
        buf.extend_from_slice(&self.closest_singer_id.to_le_bytes());
        for &id in &self.blend_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &w in &self.blend_weights {
            push_f32_le(&mut buf, w);
        }

        // Persistent Matrix vocal physiology
        push_f32_le(&mut buf, self.physiology.age_years);
        push_f32_le(&mut buf, self.physiology.fatigue);
        push_f32_le(&mut buf, self.physiology.hydration);
        push_f32_le(&mut buf, self.physiology.adrenaline);
        push_f32_le(&mut buf, self.physiology.injury);
        push_f32_le(&mut buf, self.physiology.intoxication);
        push_f32_le(&mut buf, self.physiology.hoarseness);

        // L2-normalized timbre embedding
        for &x in &self.embedding {
            push_f32_le(&mut buf, x);
        }

        // SHA-256 footer over entire preceding container
        let digest = sha256_bytes(&buf);
        buf.extend_from_slice(&digest);
        buf
    }

    /// Parses and strictly verifies a `URSDNA1` binary container.
    ///
    /// Rejects truncated/oversized buffers, wrong magic/version/flags,
    /// SHA-256 mismatches, invalid UTF-8, NaN/Inf floats, out-of-range fields,
    /// unnormalized anchor blend weights, and non-unit timbre embeddings.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < URSDNA1_MIN_BYTES {
            return Err(format!(
                "URSDNA1 too short: {} bytes (min {})",
                bytes.len(),
                URSDNA1_MIN_BYTES
            ));
        }
        if bytes.len() > URSDNA1_MAX_BYTES {
            return Err(format!(
                "URSDNA1 too large: {} bytes (max {})",
                bytes.len(),
                URSDNA1_MAX_BYTES
            ));
        }

        if &bytes[0..8] != URSDNA1_MAGIC {
            return Err("invalid URSDNA1 magic bytes".to_string());
        }

        let body_end = bytes.len() - URSDNA1_SHA256_BYTES;
        let mut expected_digest = [0u8; 32];
        expected_digest.copy_from_slice(&bytes[body_end..]);
        let actual_digest = sha256_bytes(&bytes[..body_end]);
        if !ct_eq_32(&actual_digest, &expected_digest) {
            return Err("URSDNA1 SHA-256 integrity check failed".to_string());
        }

        let mut off = 8usize;
        let version = read_u32_le(bytes, &mut off)?;
        if version != URSDNA1_VERSION {
            return Err(format!(
                "unsupported URSDNA1 version {version} (expected {URSDNA1_VERSION})"
            ));
        }
        let flags = read_u32_le(bytes, &mut off)?;
        if flags != 0 {
            return Err(format!("unsupported URSDNA1 flags: 0x{flags:08x}"));
        }
        let payload_len = read_u32_le(bytes, &mut off)? as usize;
        let actual_payload_len = body_end - URSDNA1_HEADER_BYTES;
        if payload_len != actual_payload_len {
            return Err(format!(
                "URSDNA1 payload length mismatch: header={payload_len}, actual={actual_payload_len}"
            ));
        }

        let name_len = read_u16_le(bytes, &mut off)? as usize;
        if name_len > URSDNA1_MAX_NAME_BYTES {
            return Err(format!(
                "URSDNA1 name too long: {name_len} bytes (max {URSDNA1_MAX_NAME_BYTES})"
            ));
        }
        let expected_total = URSDNA1_HEADER_BYTES
            + URSDNA1_NAME_LEN_BYTES
            + name_len
            + URSDNA1_FIXED_SCALAR_BYTES
            + URSDNA1_EMBEDDING_BYTES
            + URSDNA1_SHA256_BYTES;
        if expected_total != bytes.len() {
            return Err(format!(
                "URSDNA1 container length mismatch: expected {expected_total}, got {}",
                bytes.len()
            ));
        }

        let name_slice = &bytes[off..off + name_len];
        let name = std::str::from_utf8(name_slice)
            .map_err(|_| "URSDNA1 name is not valid UTF-8".to_string())?
            .to_string();
        off += name_len;

        let f0_median_hz = read_f32_le_finite(bytes, &mut off, "f0_median_hz")?;
        let f0_min_hz = read_f32_le_finite(bytes, &mut off, "f0_min_hz")?;
        let f0_max_hz = read_f32_le_finite(bytes, &mut off, "f0_max_hz")?;
        let spectral_tilt_db_oct = read_f32_le_finite(bytes, &mut off, "spectral_tilt_db_oct")?;
        let centroid_hz = read_f32_le_finite(bytes, &mut off, "centroid_hz")?;
        let zcr_mean = read_f32_le_finite(bytes, &mut off, "zcr_mean")?;
        let breathiness = read_f32_le_finite(bytes, &mut off, "breathiness")?;
        let brightness = read_f32_le_finite(bytes, &mut off, "brightness")?;
        let grit = read_f32_le_finite(bytes, &mut off, "grit")?;
        let chest_weight = read_f32_le_finite(bytes, &mut off, "chest_weight")?;
        let speaking_rate_syl_s = read_f32_le_finite(bytes, &mut off, "speaking_rate_syl_s")?;

        let closest_singer_id = read_u32_le(bytes, &mut off)?;
        let mut blend_ids = [0u32; 4];
        for id in &mut blend_ids {
            *id = read_u32_le(bytes, &mut off)?;
        }
        let mut blend_weights = [0.0_f32; 4];
        for (idx, w) in blend_weights.iter_mut().enumerate() {
            *w = read_f32_le_finite(bytes, &mut off, &format!("blend_weights[{idx}]"))?;
        }

        let physiology = VocalPhysiology {
            age_years: read_f32_le_finite(bytes, &mut off, "physiology.age_years")?,
            fatigue: read_f32_le_finite(bytes, &mut off, "physiology.fatigue")?,
            hydration: read_f32_le_finite(bytes, &mut off, "physiology.hydration")?,
            adrenaline: read_f32_le_finite(bytes, &mut off, "physiology.adrenaline")?,
            injury: read_f32_le_finite(bytes, &mut off, "physiology.injury")?,
            intoxication: read_f32_le_finite(bytes, &mut off, "physiology.intoxication")?,
            hoarseness: read_f32_le_finite(bytes, &mut off, "physiology.hoarseness")?,
        };

        let mut embedding = [0.0_f32; VOICE_DNA_DIM];
        for (idx, x) in embedding.iter_mut().enumerate() {
            *x = read_f32_le_finite(bytes, &mut off, &format!("embedding[{idx}]"))?;
        }

        // Strict domain validation
        if !(40.0..=1200.0).contains(&f0_median_hz)
            || !(40.0..=1200.0).contains(&f0_min_hz)
            || !(40.0..=1200.0).contains(&f0_max_hz)
            || f0_min_hz > f0_median_hz + 1e-3
            || f0_median_hz > f0_max_hz + 1e-3
        {
            return Err(format!(
                "invalid f0 range: min={f0_min_hz}, med={f0_median_hz}, max={f0_max_hz}"
            ));
        }
        if !(-48.0..=24.0).contains(&spectral_tilt_db_oct) {
            return Err(format!("spectral_tilt_db_oct out of bounds: {spectral_tilt_db_oct}"));
        }
        if !(0.0..=24_000.0).contains(&centroid_hz) {
            return Err(format!("centroid_hz out of bounds: {centroid_hz}"));
        }
        for (label, v) in [
            ("zcr_mean", zcr_mean),
            ("breathiness", breathiness),
            ("brightness", brightness),
            ("grit", grit),
            ("chest_weight", chest_weight),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("{label} out of bounds [0, 1]: {v}"));
            }
        }
        if !(0.5..=12.0).contains(&speaking_rate_syl_s) {
            return Err(format!("speaking_rate_syl_s out of bounds: {speaking_rate_syl_s}"));
        }
        let max_anchor = (URSULA_ANCHOR_COUNT - 1) as u32;
        if closest_singer_id > max_anchor {
            return Err(format!(
                "closest_singer_id out of range: {closest_singer_id} (max {max_anchor})"
            ));
        }
        let mut w_sum = 0.0_f32;
        for i in 0..4 {
            if blend_ids[i] > max_anchor {
                return Err(format!("blend_ids[{i}] out of range: {}", blend_ids[i]));
            }
            if !(0.0..=1.0).contains(&blend_weights[i]) {
                return Err(format!("blend_weights[{i}] out of range: {}", blend_weights[i]));
            }
            w_sum += blend_weights[i];
        }
        if (w_sum - 1.0).abs() > 0.02 {
            return Err(format!("blend_weights must sum to 1.0, got {w_sum}"));
        }
        physiology.validate()?;
        let emb_norm = l2_norm(&embedding);
        if (emb_norm - 1.0).abs() > 0.05 {
            return Err(format!("embedding must be L2 unit-normalized, got norm {emb_norm}"));
        }

        Ok(Self {
            name,
            f0_median_hz,
            f0_min_hz,
            f0_max_hz,
            spectral_tilt_db_oct,
            centroid_hz,
            zcr_mean,
            breathiness,
            brightness,
            grit,
            chest_weight,
            speaking_rate_syl_s,
            closest_singer_id,
            blend_ids,
            blend_weights,
            embedding,
            physiology,
        })
    }

    /// Computes cosine similarity between two `VoiceDNA` timbre embeddings (`-1.0..=1.0`).
    #[must_use]
    pub fn cosine_similarity(&self, other: &Self) -> f32 {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for i in 0..VOICE_DNA_DIM {
            let a = if self.embedding[i].is_finite() {
                self.embedding[i] as f64
            } else {
                0.0
            };
            let b = if other.embedding[i].is_finite() {
                other.embedding[i] as f64
            } else {
                0.0
            };
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let denom = (na * nb).sqrt();
        if denom < 1e-12 {
            0.0
        } else {
            (dot / denom).clamp(-1.0, 1.0) as f32
        }
    }

    /// Continuously morphs two voices (e.g., synthesizing a child's `VoiceDNA` from two parents)
    /// using geometric pitch interpolation, spherical embedding interpolation (SLERP), and
    /// re-normalized top-4 Ursula anchor weights.
    #[must_use]
    pub fn blend(&self, other: &Self, t: f32, name: &str) -> Self {
        let u = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.5 };
        let s = 1.0 - u;

        let geo_lerp = |a: f32, b: f32| -> f32 {
            let la = a.max(40.0).ln();
            let lb = b.max(40.0).ln();
            (s * la + u * lb).exp()
        };

        let mut f0_min_hz = geo_lerp(self.f0_min_hz, other.f0_min_hz);
        let f0_median_hz = geo_lerp(self.f0_median_hz, other.f0_median_hz);
        let mut f0_max_hz = geo_lerp(self.f0_max_hz, other.f0_max_hz);
        if f0_min_hz > f0_median_hz {
            f0_min_hz = f0_median_hz;
        }
        if f0_max_hz < f0_median_hz {
            f0_max_hz = f0_median_hz;
        }

        // Accumulate anchor blend weights across both parents and retain top 4.
        let mut acc = [0.0_f32; URSULA_ANCHOR_COUNT];
        for i in 0..4 {
            let id_a = (self.blend_ids[i] as usize).min(URSULA_ANCHOR_COUNT - 1);
            let id_b = (other.blend_ids[i] as usize).min(URSULA_ANCHOR_COUNT - 1);
            acc[id_a] += s * self.blend_weights[i].max(0.0);
            acc[id_b] += u * other.blend_weights[i].max(0.0);
        }
        let mut ranked: Vec<(u32, f32)> = acc
            .iter()
            .enumerate()
            .map(|(id, &w)| (id as u32, w))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut blend_ids = [0u32; 4];
        let mut blend_weights = [0.0_f32; 4];
        let mut top_sum = 0.0_f32;
        for i in 0..4 {
            blend_ids[i] = ranked[i].0;
            blend_weights[i] = ranked[i].1.max(0.0);
            top_sum += blend_weights[i];
        }
        if top_sum > 1e-8 {
            let inv = 1.0 / top_sum;
            for w in &mut blend_weights {
                *w *= inv;
            }
        } else {
            blend_weights = [1.0, 0.0, 0.0, 0.0];
        }

        let embedding = slerp_embeddings(&self.embedding, &other.embedding, u);

        Self {
            name: truncate_utf8(name, URSDNA1_MAX_NAME_BYTES).to_string(),
            f0_median_hz,
            f0_min_hz,
            f0_max_hz,
            spectral_tilt_db_oct: s * self.spectral_tilt_db_oct + u * other.spectral_tilt_db_oct,
            centroid_hz: (s * self.centroid_hz.max(50.0).ln() + u * other.centroid_hz.max(50.0).ln())
                .exp(),
            zcr_mean: clamp_unit(s * self.zcr_mean + u * other.zcr_mean),
            breathiness: clamp_unit(s * self.breathiness + u * other.breathiness),
            brightness: clamp_unit(s * self.brightness + u * other.brightness),
            grit: clamp_unit(s * self.grit + u * other.grit),
            chest_weight: clamp_unit(s * self.chest_weight + u * other.chest_weight),
            speaking_rate_syl_s: (s * self.speaking_rate_syl_s + u * other.speaking_rate_syl_s)
                .clamp(0.5, 12.0),
            closest_singer_id: blend_ids[0],
            blend_ids,
            blend_weights,
            embedding,
            physiology: self.physiology.blend(&other.physiology, u),
        }
    }

    /// Encodes this `VoiceDNA` as a compact JSON object string.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(2560);
        out.push_str("{\"format\":\"URSDNA1\",\"version\":");
        out.push_str(&URSDNA1_VERSION.to_string());
        out.push_str(",\"name\":");
        json_escape(&self.name, &mut out);
        out.push_str(",\"f0_median_hz\":");
        out.push_str(&fmt_f32(self.f0_median_hz, 3));
        out.push_str(",\"f0_min_hz\":");
        out.push_str(&fmt_f32(self.f0_min_hz, 3));
        out.push_str(",\"f0_max_hz\":");
        out.push_str(&fmt_f32(self.f0_max_hz, 3));
        out.push_str(",\"spectral_tilt_db_oct\":");
        out.push_str(&fmt_f32(self.spectral_tilt_db_oct, 3));
        out.push_str(",\"centroid_hz\":");
        out.push_str(&fmt_f32(self.centroid_hz, 2));
        out.push_str(",\"zcr_mean\":");
        out.push_str(&fmt_f32(self.zcr_mean, 5));
        out.push_str(",\"breathiness\":");
        out.push_str(&fmt_f32(self.breathiness, 4));
        out.push_str(",\"brightness\":");
        out.push_str(&fmt_f32(self.brightness, 4));
        out.push_str(",\"grit\":");
        out.push_str(&fmt_f32(self.grit, 4));
        out.push_str(",\"chest_weight\":");
        out.push_str(&fmt_f32(self.chest_weight, 4));
        out.push_str(",\"speaking_rate_syl_s\":");
        out.push_str(&fmt_f32(self.speaking_rate_syl_s, 3));
        out.push_str(",\"closest_singer_id\":");
        out.push_str(&self.closest_singer_id.to_string());
        out.push_str(",\"blend_ids\":[");
        for (i, id) in self.blend_ids.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&id.to_string());
        }
        out.push_str("],\"blend_weights\":[");
        for (i, w) in self.blend_weights.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&fmt_f32(*w, 5));
        }
        out.push_str("],\"physiology\":{\"age_years\":");
        out.push_str(&fmt_f32(self.physiology.age_years, 2));
        out.push_str(",\"fatigue\":");
        out.push_str(&fmt_f32(self.physiology.fatigue, 4));
        out.push_str(",\"hydration\":");
        out.push_str(&fmt_f32(self.physiology.hydration, 4));
        out.push_str(",\"adrenaline\":");
        out.push_str(&fmt_f32(self.physiology.adrenaline, 4));
        out.push_str(",\"injury\":");
        out.push_str(&fmt_f32(self.physiology.injury, 4));
        out.push_str(",\"intoxication\":");
        out.push_str(&fmt_f32(self.physiology.intoxication, 4));
        out.push_str(",\"hoarseness\":");
        out.push_str(&fmt_f32(self.physiology.hoarseness, 4));
        out.push_str("},\"embedding_dim\":");
        out.push_str(&VOICE_DNA_DIM.to_string());
        out.push_str(",\"embedding\":[");
        for (i, x) in self.embedding.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&fmt_f32(*x, 6));
        }
        out.push_str("]}");
        out
    }
}

// ---------------------------------------------------------------------------
// 22-Anchor Ursula Manifold Projection — Single Source: `shell::VOICE_ANCHORS_22`
// Native 4-D match on `(register_midi, brightness, breathiness, weight)`.
// ---------------------------------------------------------------------------

fn project_onto_anchors(
    f0_hz: f32,
    _centroid_hz: f32,
    tilt_db_oct: f32,
    breathiness: f32,
    _grit: f32,
    chest_weight: f32,
) -> (u32, [u32; 4], [f32; 4]) {
    let target_midi = 69.0_f32 + 12.0_f32 * (f0_hz.max(40.0) / 440.0_f32).log2();
    let target_brightness = ((tilt_db_oct + 9.5_f32) / 5.0_f32).clamp(-1.0, 1.0);
    let target_weight = (chest_weight * 2.0_f32 - 1.0_f32).clamp(-1.0, 1.0);
    let mut dists = [(0u32, 0.0_f32); URSULA_ANCHOR_COUNT];

    for (i, anchor) in VOICE_ANCHORS_22.iter().enumerate() {
        let d_midi = (target_midi - anchor.register_midi as f32) / 3.5;
        let d_bright = (target_brightness - anchor.brightness as f32) / 0.50;
        let d_breath = (breathiness - anchor.breathiness as f32) / 0.32;
        let d_weight = (target_weight - anchor.weight as f32) / 0.50;
        let dist2 = 2.2 * d_midi * d_midi
            + 1.0 * d_bright * d_bright
            + 1.5 * d_breath * d_breath
            + 1.1 * d_weight * d_weight;
        dists[i] = (anchor.singer_id as u32, dist2);
    }

    dists.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let min_d2 = dists[0].1;
    let mut blend_ids = [0u32; 4];
    let mut blend_weights = [0.0_f32; 4];
    let mut sum = 0.0_f32;
    for i in 0..4 {
        blend_ids[i] = dists[i].0;
        let w = (-(dists[i].1 - min_d2)).exp().max(0.0);
        blend_weights[i] = w;
        sum += w;
    }
    if sum > 1e-8 {
        let inv = 1.0 / sum;
        for w in &mut blend_weights {
            *w *= inv;
        }
    } else {
        blend_weights = [1.0, 0.0, 0.0, 0.0];
    }

    (blend_ids[0], blend_ids, blend_weights)
}

// ---------------------------------------------------------------------------
// Compact 512-point Radix-2 Cooley-Tukey FFT & Acoustic Analyzer
// ---------------------------------------------------------------------------

const FFT_N: usize = 512;
const MEL_BANDS: usize = 32;

fn fft_512_mag(re: &mut [f32; FFT_N], im: &mut [f32; FFT_N], mag_out: &mut [f32; FFT_N / 2 + 1]) {
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..FFT_N {
        let mut bit = FFT_N >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= FFT_N {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f32);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut i = 0usize;
        while i < FFT_N {
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_im = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_wr = wr * wlen_re - wi * wlen_im;
                wi = wr * wlen_im + wi * wlen_re;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }

    for k in 0..=FFT_N / 2 {
        mag_out[k] = (re[k] * re[k] + im[k] * im[k]).sqrt();
    }
}

fn estimate_f0_autocorr(frame: &[f32], sr: f32) -> Option<(f32, f32)> {
    // Decimate by 2 inside the frame so lag search covers 65..=650 Hz cleanly & ultra fast.
    let ds_n = frame.len() / 2;
    if ds_n < 80 {
        return None;
    }
    let eff_sr = sr * 0.5;
    let min_lag = ((eff_sr / 650.0).floor() as usize).max(4);
    let max_lag = ((eff_sr / 65.0).ceil() as usize).min(ds_n - 8);
    if min_lag >= max_lag {
        return None;
    }

    let mut ds = [0.0_f32; 256];
    let n = ds_n.min(256);
    let mut mean = 0.0_f32;
    for i in 0..n {
        let v = 0.5 * (frame[2 * i] + frame[2 * i + 1]);
        ds[i] = v;
        mean += v;
    }
    mean /= n as f32;
    let mut e0 = 0.0_f32;
    for v in &mut ds[..n] {
        *v -= mean;
        e0 += *v * *v;
    }
    if e0 < 1e-6 {
        return None;
    }

    let max_lag = max_lag.min(n - 8);
    let mut best_lag = 0usize;
    let mut best_r = 0.0_f32;
    let mut corr_vals = [0.0_f32; 256];

    for lag in min_lag..=max_lag {
        let len = n - lag;
        let mut num = 0.0_f32;
        let mut ea = 0.0_f32;
        let mut eb = 0.0_f32;
        for i in 0..len {
            let a = ds[i];
            let b = ds[i + lag];
            num += a * b;
            ea += a * a;
            eb += b * b;
        }
        let denom = (ea * eb).sqrt();
        let r = if denom > 1e-8 { num / denom } else { 0.0 };
        corr_vals[lag] = r;
        if r > best_r {
            best_r = r;
            best_lag = lag;
        }
    }

    if best_r < 0.42 || best_lag == 0 {
        return None;
    }

    // Prefer the earliest strong local peak (prevents octave-down errors on harmonic tones).
    let thresh = best_r * 0.90;
    let mut chosen = best_lag;
    for lag in (min_lag + 1)..max_lag {
        let r = corr_vals[lag];
        if r >= thresh && r >= corr_vals[lag - 1] && r >= corr_vals[lag + 1] {
            chosen = lag;
            break;
        }
    }

    // Parabolic refinement around `chosen`.
    let refined_lag = if chosen > min_lag && chosen < max_lag {
        let y0 = corr_vals[chosen - 1];
        let y1 = corr_vals[chosen];
        let y2 = corr_vals[chosen + 1];
        let denom = 2.0 * (2.0 * y1 - y0 - y2);
        if denom.abs() > 1e-6 {
            (chosen as f32 + (y0 - y2) / denom).clamp(min_lag as f32, max_lag as f32)
        } else {
            chosen as f32
        }
    } else {
        chosen as f32
    };

    let f0 = eff_sr / refined_lag;
    if (65.0..=650.0).contains(&f0) {
        Some((f0, corr_vals[chosen].clamp(0.0, 1.0)))
    } else {
        None
    }
}

fn percentile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - lo as f32;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Fast zero-dependency 1-sample acoustic timbre encoder (`< 15 ms` on 5 s 48 kHz WAV).
///
/// Extracts F0 statistics, spectral envelope, spectral tilt/centroid, voice quality
/// descriptors (`breathiness`, `brightness`, `grit`, `chest_weight`), speaking rate,
/// top-4 Ursula anchor manifold projection, and a discriminative L2-normalized 256-d
/// acoustic timbre embedding.
pub fn extract_voice_dna_from_pcm(
    name: &str,
    pcm: &[f32],
    sample_rate: u32,
) -> Result<VoiceDNA, String> {
    if !(8_000..=192_000).contains(&sample_rate) {
        return Err(format!(
            "unsupported sample_rate {sample_rate} (expected 8000..=192000)"
        ));
    }
    if pcm.is_empty() {
        return Err("cannot extract VoiceDNA from empty PCM buffer".to_string());
    }

    // Decimate with box-average anti-aliasing to ~16 kHz for speed & bounded spectrum.
    let step = ((sample_rate as f32 / 16_000.0).round() as usize).max(1);
    let eff_sr = sample_rate as f32 / step as f32;
    let ds_len = pcm.len() / step;
    if ds_len < FFT_N {
        return Err(format!(
            "audio too short ({} samples at {sample_rate} Hz; need >= ~{} samples)",
            pcm.len(),
            FFT_N * step
        ));
    }

    let mut sig = Vec::with_capacity(ds_len);
    let inv_step = 1.0 / step as f32;
    for i in 0..ds_len {
        let base = i * step;
        let mut acc = 0.0_f32;
        for j in 0..step {
            let s = pcm[base + j];
            if s.is_finite() {
                acc += s;
            }
        }
        sig.push(acc * inv_step);
    }

    // Compute frame RMS across non-overlapping 256-sample hops to locate active speech.
    let hop = 256usize;
    let n_hops = (sig.len().saturating_sub(FFT_N)) / hop + 1;
    let mut hop_rms = Vec::with_capacity(n_hops);
    let mut peak_rms = 0.0_f32;
    for h in 0..n_hops {
        let start = h * hop;
        let slice = &sig[start..start + FFT_N];
        let mut e = 0.0_f32;
        for &x in slice {
            e += x * x;
        }
        let rms = (e / FFT_N as f32).sqrt();
        if rms > peak_rms {
            peak_rms = rms;
        }
        hop_rms.push(rms);
    }

    if peak_rms < 1e-4 {
        return Err("audio appears silent (peak RMS < 1e-4)".to_string());
    }

    let gate = (peak_rms * 0.12).max(1e-4);
    let active_indices: Vec<usize> = hop_rms
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| if r >= gate { Some(i) } else { None })
        .collect();
    if active_indices.is_empty() {
        return Err("no active voiced/speech frames above energy gate".to_string());
    }

    // Cap to at most 64 evenly sampled active frames so extraction is strictly O(1).
    let max_frames = 64usize;
    let stride = (active_indices.len() + max_frames - 1) / max_frames;
    let sampled: Vec<usize> = active_indices.iter().copied().step_by(stride).collect();

    // Precompute Hann window and log-spaced band edges (65 Hz..=min(7600, Nyquist)).
    let mut hann = [0.0_f32; FFT_N];
    for i in 0..FFT_N {
        hann[i] = 0.5 * (1.0 - (2.0 * PI * i as f32 / (FFT_N - 1) as f32).cos());
    }
    let nyquist = eff_sr * 0.5;
    let f_min = 65.0_f32;
    let f_max = nyquist.min(7600.0).max(f_min + 500.0);
    let bin_hz = eff_sr / FFT_N as f32;
    let lf_min = f_min.ln();
    let lf_span = (f_max / f_min).ln();

    let mut band_centers = [0.0_f32; MEL_BANDS];
    let mut band_lo = [0usize; MEL_BANDS];
    let mut band_hi = [0usize; MEL_BANDS];
    for b in 0..MEL_BANDS {
        let f0 = (lf_min + lf_span * (b as f32 / MEL_BANDS as f32)).exp();
        let f1 = (lf_min + lf_span * ((b + 1) as f32 / MEL_BANDS as f32)).exp();
        band_centers[b] = (f0 * f1).sqrt();
        let lo = ((f0 / bin_hz).floor() as usize).clamp(1, FFT_N / 2);
        let hi = ((f1 / bin_hz).ceil() as usize).clamp(lo + 1, FFT_N / 2 + 1);
        band_lo[b] = lo;
        band_hi[b] = hi;
    }

    let mut re = [0.0_f32; FFT_N];
    let mut im = [0.0_f32; FFT_N];
    let mut mag = [0.0_f32; FFT_N / 2 + 1];

    let mut band_mean = [0.0_f64; MEL_BANDS];
    let mut band_sq = [0.0_f64; MEL_BANDS];
    let mut prev_band = [0.0_f32; MEL_BANDS];
    let mut band_delta = [0.0_f64; MEL_BANDS];
    let mut delta_count = 0usize;

    let mut f0_vals = Vec::with_capacity(sampled.len());
    let mut harmonicity_sum = 0.0_f32;
    let mut zcr_sum = 0.0_f64;
    let mut centroid_num = 0.0_f64;
    let mut centroid_den = 0.0_f64;
    let mut low_energy = 0.0_f64;
    let mut high_energy = 0.0_f64;
    let mut total_energy = 0.0_f64;
    let mut flatness_sum = 0.0_f64;

    for (fi, &hop_idx) in sampled.iter().enumerate() {
        let start = hop_idx * hop;
        let frame = &sig[start..start + FFT_N];

        // Zero-crossing rate
        let mut zc = 0usize;
        for i in 1..FFT_N {
            if (frame[i] >= 0.0) != (frame[i - 1] >= 0.0) {
                zc += 1;
            }
        }
        zcr_sum += zc as f64 / (FFT_N - 1) as f64;

        // Pitch estimate (YIN-style normalized autocorr)
        if let Some((f0, harm)) = estimate_f0_autocorr(frame, eff_sr) {
            f0_vals.push(f0);
            harmonicity_sum += harm;
        }

        // Windowed FFT
        for i in 0..FFT_N {
            re[i] = frame[i] * hann[i];
            im[i] = 0.0;
        }
        fft_512_mag(&mut re, &mut im, &mut mag);

        // Spectral centroid, chest/high energy ratios, flatness
        let mut log_mag_sum = 0.0_f64;
        let mut lin_mag_sum = 0.0_f64;
        let mut bin_count = 0usize;
        for (k, &m) in mag.iter().enumerate().skip(1) {
            let f = k as f32 * bin_hz;
            if f > f_max {
                break;
            }
            let p = (m * m) as f64;
            centroid_num += (f as f64) * p;
            centroid_den += p;
            total_energy += p;
            if f <= 450.0 {
                low_energy += p;
            }
            if f >= 2200.0 {
                high_energy += p;
            }
            let md = (m as f64).max(1e-7);
            log_mag_sum += md.ln();
            lin_mag_sum += md;
            bin_count += 1;
        }
        if bin_count > 0 && lin_mag_sum > 1e-8 {
            let geo = (log_mag_sum / bin_count as f64).exp();
            let ari = lin_mag_sum / bin_count as f64;
            flatness_sum += (geo / ari).clamp(0.0, 1.0);
        }

        // Log-spaced spectral bands (volume-invariant zero-mean per frame)
        let mut cur_band = [0.0_f32; MEL_BANDS];
        let mut b_mean = 0.0_f32;
        for b in 0..MEL_BANDS {
            let mut sum = 0.0_f64;
            let lo = band_lo[b];
            let hi = band_hi[b];
            for &m in &mag[lo..hi] {
                sum += (m * m) as f64;
            }
            let avg_db = (10.0 * (sum / (hi - lo).max(1) as f64 + 1e-10).log10()) as f32;
            cur_band[b] = avg_db;
            b_mean += avg_db;
        }
        b_mean /= MEL_BANDS as f32;
        for b in 0..MEL_BANDS {
            let v = cur_band[b] - b_mean;
            band_mean[b] += v as f64;
            band_sq[b] += (v as f64) * (v as f64);
            if fi > 0 {
                band_delta[b] += (v - prev_band[b]).abs() as f64;
            }
            prev_band[b] = v;
        }
        if fi > 0 {
            delta_count += 1;
        }
    }

    let n_frames = sampled.len() as f64;
    let zcr_mean = clamp_unit((zcr_sum / n_frames) as f32);
    let centroid_hz = if centroid_den > 1e-12 {
        (centroid_num / centroid_den) as f32
    } else {
        1500.0
    }
    .clamp(60.0, nyquist.max(60.0));
    let mean_flatness = (flatness_sum / n_frames) as f32;
    let mean_harm = if !f0_vals.is_empty() {
        (harmonicity_sum / f0_vals.len() as f32).clamp(0.0, 1.0)
    } else {
        0.35
    };

    let mut mel_mean = [0.0_f32; MEL_BANDS];
    let mut mel_std = [0.0_f32; MEL_BANDS];
    let mut mel_del = [0.0_f32; MEL_BANDS];
    for b in 0..MEL_BANDS {
        let mu = band_mean[b] / n_frames;
        let var = (band_sq[b] / n_frames - mu * mu).max(0.0);
        mel_mean[b] = mu as f32;
        mel_std[b] = var.sqrt() as f32;
        mel_del[b] = if delta_count > 0 {
            (band_delta[b] / delta_count as f64) as f32
        } else {
            0.0
        };
    }

    // Pitch quantiles (computed before tilt so sub-F0 silence never biases OLS slope)
    f0_vals.sort_by(|a, b| a.total_cmp(b));
    let (f0_min_hz, f0_median_hz, f0_max_hz) = if !f0_vals.is_empty() {
        let p10 = percentile_sorted(&f0_vals, 0.10).clamp(65.0, 650.0);
        let p50 = percentile_sorted(&f0_vals, 0.50).clamp(65.0, 650.0);
        let p90 = percentile_sorted(&f0_vals, 0.90).clamp(65.0, 650.0);
        (p10.min(p50), p50, p90.max(p50))
    } else {
        // Unvoiced fallback anchored near spectral centroid proxy
        let est = (centroid_hz * 0.12).clamp(90.0, 320.0);
        (est * 0.9, est, est * 1.1)
    };

    // Spectral tilt (dB / octave) via OLS regression on log2(center_hz) vs mel_mean
    // restricted to bands >= 0.85 * f0_median_hz so silent sub-F0 floor never flips tilt positive.
    let tilt_min_hz = f0_median_hz * 0.85;
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    let mut tilt_n = 0usize;
    for b in 0..MEL_BANDS {
        if band_centers[b] < tilt_min_hz {
            continue;
        }
        let x = band_centers[b].max(40.0).log2() as f64;
        let y = mel_mean[b] as f64;
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
        tilt_n += 1;
    }
    if tilt_n < 4 {
        sx = 0.0;
        sy = 0.0;
        sxx = 0.0;
        sxy = 0.0;
        tilt_n = MEL_BANDS;
        for b in 0..MEL_BANDS {
            let x = band_centers[b].max(40.0).log2() as f64;
            let y = mel_mean[b] as f64;
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
    }
    let denom = tilt_n as f64 * sxx - sx * sx;
    let spectral_tilt_db_oct = if denom.abs() > 1e-8 {
        ((tilt_n as f64 * sxy - sx * sy) / denom) as f32
    } else {
        -9.0
    }
    .clamp(-48.0, 24.0);

    // Perceptual voice quality features
    let tot = total_energy.max(1e-12);
    let low_ratio = (low_energy / tot) as f32;
    let high_ratio = (high_energy / tot) as f32;
    // Pitch-anchored chest weight avoids saturating female sopranos whose F0 < 450 Hz.
    let register_weight = ((370.0 - f0_median_hz) / 260.0).clamp(0.0, 1.0);
    let chest_weight = clamp_unit(0.65 * register_weight + 0.35 * low_ratio);
    let brightness = clamp_unit(
        ((centroid_hz.max(200.0).ln() - 450.0_f32.ln()) / (4200.0_f32.ln() - 450.0_f32.ln()))
            * 0.72
            + high_ratio * 0.55,
    );
    let breathiness = clamp_unit(0.55 * mean_flatness + 0.45 * (1.0 - mean_harm));
    let grit = clamp_unit(
        0.40 * (1.0 - mean_harm)
            + 0.35 * ((spectral_tilt_db_oct + 14.0) / 14.0).clamp(0.0, 1.0)
            + 0.25 * (mel_del.iter().sum::<f32>() / (MEL_BANDS as f32 * 14.0)).clamp(0.0, 1.0),
    );

    // Speaking rate estimate via syllable-rate RMS envelope peaks on active span
    let hop_dt = hop as f32 / eff_sr;
    let active_dur_s = (active_indices.len() as f32 * hop_dt).max(0.25);
    let mut peaks = 0usize;
    let mut last_peak_idx: Option<usize> = None;
    let min_syl_hops = ((0.11 / hop_dt).round() as usize).max(2);
    for i in 1..hop_rms.len().saturating_sub(1) {
        let r = hop_rms[i];
        if r >= gate * 1.35 && r >= hop_rms[i - 1] && r > hop_rms[i + 1] {
            let ok = match last_peak_idx {
                Some(prev) => i.saturating_sub(prev) >= min_syl_hops,
                None => true,
            };
            if ok {
                peaks += 1;
                last_peak_idx = Some(i);
            }
        }
    }
    let speaking_rate_syl_s = if peaks >= 2 {
        (peaks as f32 / active_dur_s).clamp(1.5, 8.0)
    } else {
        4.0
    };

    // Anchor manifold projection
    let (closest_singer_id, blend_ids, blend_weights) = project_onto_anchors(
        f0_median_hz,
        centroid_hz,
        spectral_tilt_db_oct,
        breathiness,
        grit,
        chest_weight,
    );

    // Discriminative 256-d acoustic timbre embedding (L2 unit-normalized)
    let mut embedding = [0.0_f32; VOICE_DNA_DIM];

    // [0..32]: normalized log-mel spectral envelope (vocal tract & timbre shape)
    for b in 0..MEL_BANDS {
        embedding[b] = (mel_mean[b] / 24.0).clamp(-3.0, 3.0) * 1.35;
    }
    // [32..64]: spectral band dynamic std-dev
    for b in 0..MEL_BANDS {
        embedding[32 + b] = ((mel_std[b] - 4.0) / 10.0).clamp(-2.5, 2.5) * 0.45;
    }
    // [64..96]: band slope / adjacent formant gradient
    for b in 0..MEL_BANDS {
        let next = mel_mean[(b + 1).min(MEL_BANDS - 1)];
        let prev = mel_mean[b.saturating_sub(1)];
        embedding[64 + b] = ((next - prev) / 16.0).clamp(-2.5, 2.5) * 0.85;
    }
    // [96..128]: 32 DCT-II cepstral coefficients (MFCC analog)
    let dct_scale = (2.0 / MEL_BANDS as f32).sqrt();
    let mut cep = [0.0_f32; MEL_BANDS];
    for k in 0..MEL_BANDS {
        let mut s = 0.0_f32;
        for n in 0..MEL_BANDS {
            let ang = PI * (k as f32) * (n as f32 + 0.5) / MEL_BANDS as f32;
            s += mel_mean[n] * ang.cos();
        }
        let c = s * dct_scale * if k == 0 { 0.0 } else { 1.0 };
        cep[k] = (c / 30.0).clamp(-3.0, 3.0);
        embedding[96 + k] = cep[k] * 1.15;
    }
    // [128..192]: multi-scale F0 & voice-quality harmonic descriptors
    let lf0_norm = ((f0_median_hz.max(60.0).ln() - 180.0_f32.ln()) / 0.85).clamp(-2.5, 2.5);
    let lf0_min_norm = ((f0_min_hz.max(60.0).ln() - 180.0_f32.ln()) / 0.85).clamp(-2.5, 2.5);
    let lf0_max_norm = ((f0_max_hz.max(60.0).ln() - 180.0_f32.ln()) / 0.85).clamp(-2.5, 2.5);
    let f0_spread = ((f0_max_hz / f0_min_hz.max(1.0)).ln() / 0.7).clamp(0.0, 2.5);
    let lcent_norm = ((centroid_hz.max(80.0).ln() - 1800.0_f32.ln()) / 0.75).clamp(-2.5, 2.5);
    let tilt_norm = ((spectral_tilt_db_oct + 9.0) / 8.0).clamp(-2.5, 2.5);

    let core_feats = [
        lf0_norm * 1.6,
        lf0_min_norm * 1.2,
        lf0_max_norm * 1.2,
        f0_spread * 0.6,
        lcent_norm * 1.3,
        tilt_norm * 1.1,
        (zcr_mean - 0.08) * 3.0,
        (breathiness - 0.4) * 1.5,
        (brightness - 0.5) * 1.6,
        (grit - 0.4) * 1.2,
        (chest_weight - 0.4) * 1.6,
        (mean_harm - 0.6) * 1.3,
        (low_ratio - 0.35) * 1.8,
        (high_ratio - 0.15) * 1.8,
        (mean_flatness - 0.25) * 1.4,
        (speaking_rate_syl_s - 4.0) * 0.35,
    ];
    for (i, &cf) in core_feats.iter().enumerate() {
        embedding[128 + i] = cf;
    }
    // Sinusoidal positional encodings of pitch & brightness (strongly separates vocal registers)
    for k in 0..24 {
        let freq = 0.6 + k as f32 * 0.22;
        embedding[144 + k] = (lf0_norm * freq).sin() * 0.38;
        embedding[168 + k] = (lcent_norm * freq).cos() * 0.26;
    }
    // [192..256]: deterministic structured cross-band identity signature
    for i in 0..64 {
        let a = mel_mean[i % MEL_BANDS] / 24.0;
        let b = cep[(i * 5 + 3) % MEL_BANDS];
        let c = core_feats[i % core_feats.len()];
        let sign = if ((i * 13 + 7) & 1) == 0 { 1.0 } else { -1.0 };
        embedding[192 + i] = (0.45 * a + 0.35 * b + 0.20 * sign * c) * 0.42;
    }

    normalize_embedding(&mut embedding);

    Ok(VoiceDNA {
        name: truncate_utf8(name, URSDNA1_MAX_NAME_BYTES).to_string(),
        f0_median_hz,
        f0_min_hz,
        f0_max_hz,
        spectral_tilt_db_oct,
        centroid_hz,
        zcr_mean,
        breathiness,
        brightness,
        grit,
        chest_weight,
        speaking_rate_syl_s,
        closest_singer_id,
        blend_ids,
        blend_weights,
        embedding,
        physiology: VocalPhysiology::default(),
    })
}

// ---------------------------------------------------------------------------
// Foreplay-Exact Lip-Sync Viseme Timeline (PhonemeToken 0..=14)
// ---------------------------------------------------------------------------

/// Single lip-sync viseme frame aligned to Foreplay's `PhonemeToken` (`0..=14`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisemeFrame {
    pub time_s: f32,
    /// Foreplay `PersonaSpeechAudioBridge::phoneme_from_id` ID (`0..=14`).
    pub phoneme_id: u8,
    pub amplitude: f32,
    pub jaw_open: f32,
    pub mouth_funnel: f32,
    pub mouth_pucker: f32,
    pub mouth_smile: f32,
    pub lip_press: f32,
    pub tongue_up: f32,
}

/// Maps an ARPAbet phoneme token (case-insensitive, optional trailing stress digit
/// such as `"AA1"` or `"IY0"`) to Foreplay's exact `0..=14` `PhonemeToken` ID.
#[must_use]
pub fn arpabet_to_foreplay_viseme_id(ph: &str) -> u8 {
    let trimmed = ph.trim();
    if trimmed.is_empty() {
        return 0;
    }
    // Strip trailing ASCII stress digits (0, 1, 2)
    let base = trimmed.trim_end_matches(|c: char| c.is_ascii_digit());
    let mut buf = [0u8; 8];
    let bytes = base.as_bytes();
    if bytes.len() > buf.len() {
        return 0;
    }
    for (i, &b) in bytes.iter().enumerate() {
        buf[i] = b.to_ascii_lowercase();
    }
    match &buf[..bytes.len()] {
        b"sil" | b"sp" | b"spn" | b"pau" | b"br" | b"ap" => 0, // Sil
        b"p" | b"b" | b"m" | b"pp" => 1,                       // PP
        b"f" | b"v" | b"ff" => 2,                              // FF
        b"th" | b"dh" => 3,                                    // TH
        b"t" | b"d" | b"l" | b"dd" | b"dx" => 4,               // DD
        b"k" | b"g" | b"hh" | b"h" | b"kk" => 5,               // KK
        b"ch" | b"jh" | b"sh" | b"zh" => 6,                    // CH
        b"s" | b"z" | b"ss" => 7,                              // SS
        b"n" | b"ng" | b"nn" => 8,                             // NN
        b"r" | b"er" | b"w" | b"rr" => 9,                      // RR
        b"aa" | b"ae" | b"ah" | b"ao" | b"aw" | b"ay" | b"ax" => 10, // AA
        b"iy" | b"ey" | b"y" | b"ee" => 11,                    // EE
        b"ih" | b"eh" => 12,                                   // IH
        b"ow" | b"oy" | b"oh" => 13,                           // OH
        b"uw" | b"uh" | b"ou" => 14,                           // OU
        _ => 0,
    }
}

#[inline]
fn viseme_targets(id: u8) -> (f32, f32, f32, f32, f32, f32) {
    // Returns (jaw_open, mouth_funnel, mouth_pucker, mouth_smile, lip_press, tongue_up)
    // grounded in Foreplay `PhonemeToken::target_facs`.
    match id {
        1 => (0.00, 0.00, 0.00, 0.00, 0.85, 0.00), // PP
        2 => (0.12, 0.00, 0.00, 0.00, 0.55, 0.00), // FF
        3 => (0.22, 0.00, 0.00, 0.00, 0.00, 0.45), // TH
        4 => (0.28, 0.00, 0.00, 0.00, 0.00, 0.60), // DD
        5 => (0.35, 0.00, 0.00, 0.00, 0.00, 0.35), // KK
        6 => (0.24, 0.60, 0.00, 0.00, 0.00, 0.35), // CH
        7 => (0.14, 0.00, 0.00, 0.35, 0.00, 0.50), // SS
        8 => (0.18, 0.00, 0.00, 0.00, 0.30, 0.70), // NN
        9 => (0.20, 0.35, 0.45, 0.00, 0.00, 0.40), // RR
        10 => (0.78, 0.00, 0.00, 0.00, 0.00, 0.00), // AA
        11 => (0.20, 0.00, 0.00, 0.50, 0.00, 0.00), // EE
        12 => (0.34, 0.00, 0.00, 0.25, 0.00, 0.00), // IH
        13 => (0.52, 0.72, 0.35, 0.00, 0.00, 0.00), // OH
        14 => (0.22, 0.45, 0.85, 0.00, 0.00, 0.00), // OU
        _ => (0.00, 0.00, 0.00, 0.00, 0.00, 0.00),  // Sil
    }
}

/// Builds a single Foreplay-aligned `VisemeFrame` from an ARPAbet symbol and amplitude.
#[must_use]
pub fn viseme_frame_from_arpabet(time_s: f32, ph: &str, amplitude: f32) -> VisemeFrame {
    let t = if time_s.is_finite() { time_s.max(0.0) } else { 0.0 };
    let amp = clamp_unit(amplitude);
    let phoneme_id = arpabet_to_foreplay_viseme_id(ph);
    let (jaw, funnel, pucker, smile, press, tongue) = viseme_targets(phoneme_id);
    VisemeFrame {
        time_s: t,
        phoneme_id,
        amplitude: amp,
        jaw_open: clamp_unit(jaw * amp),
        mouth_funnel: clamp_unit(funnel * amp),
        mouth_pucker: clamp_unit(pucker * amp),
        mouth_smile: clamp_unit(smile * amp),
        lip_press: clamp_unit(press * amp),
        tongue_up: clamp_unit(tongue * amp),
    }
}

/// Samples a PCM waveform and timed ARPAbet phoneme spans `(start_s, end_s, ph)`
/// into a uniform Foreplay `0..=14` viseme timeline.
#[must_use]
pub fn extract_viseme_timeline_from_pcm(
    pcm: &[f32],
    sample_rate: u32,
    hop_s: f32,
    timed_phonemes: &[(f32, f32, &str)],
) -> Vec<VisemeFrame> {
    if pcm.is_empty() || sample_rate == 0 || !hop_s.is_finite() || hop_s <= 0.0 {
        return Vec::new();
    }
    let hop_samples = ((sample_rate as f32 * hop_s).round() as usize).max(1);
    let n_frames = (pcm.len() + hop_samples - 1) / hop_samples;

    // Pre-compute normalized RMS envelope per hop.
    let mut rms = Vec::with_capacity(n_frames);
    let mut peak = 0.0_f32;
    for i in 0..n_frames {
        let s0 = i * hop_samples;
        let s1 = (s0 + hop_samples).min(pcm.len());
        let mut e = 0.0_f32;
        for &x in &pcm[s0..s1] {
            let v = if x.is_finite() { x } else { 0.0 };
            e += v * v;
        }
        let r = (e / (s1 - s0).max(1) as f32).sqrt();
        if r > peak {
            peak = r;
        }
        rms.push(r);
    }
    let inv_peak = if peak > 1e-6 { 1.0 / peak } else { 0.0 };

    // Sort spans once by start time for linear cursor lookup.
    let mut spans: Vec<(f32, f32, &str)> = timed_phonemes
        .iter()
        .copied()
        .filter(|(a, b, _)| a.is_finite() && b.is_finite() && *b > *a)
        .collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut out = Vec::with_capacity(n_frames);
    let mut cursor = 0usize;
    for (i, &r) in rms.iter().enumerate() {
        let t = (i as f32 + 0.5) * hop_s;
        while cursor < spans.len() && spans[cursor].1 <= t {
            cursor += 1;
        }
        let active_ph = if cursor < spans.len() && spans[cursor].0 <= t && t < spans[cursor].1 {
            spans[cursor].2
        } else {
            "sil"
        };
        let amp = (r * inv_peak).clamp(0.0, 1.0);
        out.push(viseme_frame_from_arpabet(i as f32 * hop_s, active_ph, amp));
    }
    out
}

/// Serializes a slice of `VisemeFrame`s as a compact JSON array string.
#[must_use]
pub fn visemes_to_json(frames: &[VisemeFrame]) -> String {
    let mut out = String::with_capacity(frames.len() * 128 + 2);
    out.push('[');
    for (i, f) in frames.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"time_s\":");
        out.push_str(&fmt_f32(f.time_s, 4));
        out.push_str(",\"phoneme_id\":");
        out.push_str(&f.phoneme_id.to_string());
        out.push_str(",\"amplitude\":");
        out.push_str(&fmt_f32(f.amplitude, 4));
        out.push_str(",\"jaw_open\":");
        out.push_str(&fmt_f32(f.jaw_open, 4));
        out.push_str(",\"mouth_funnel\":");
        out.push_str(&fmt_f32(f.mouth_funnel, 4));
        out.push_str(",\"mouth_pucker\":");
        out.push_str(&fmt_f32(f.mouth_pucker, 4));
        out.push_str(",\"mouth_smile\":");
        out.push_str(&fmt_f32(f.mouth_smile, 4));
        out.push_str(",\"lip_press\":");
        out.push_str(&fmt_f32(f.lip_press, 4));
        out.push_str(",\"tongue_up\":");
        out.push_str(&fmt_f32(f.tongue_up, 4));
        out.push('}');
    }
    out.push(']');
    out
}

// ---------------------------------------------------------------------------
// Zero-Dependency `URSSPK01` (`EcapaTinyMLX`) FP16 Binary Loader
// Exact byte-for-byte contract with `python/train_ursula_uni_speech.py`:
//   `<8s4I` header (24 B) + fixed-order `<f2` weights + 32 B SHA-256 footer.
// ---------------------------------------------------------------------------

/// Magic bytes for `URSSPK01` (`EcapaTinyMLX`) FP16 speaker encoder binaries.
pub const URSSPK01_MAGIC: &[u8; 8] = b"URSSPK01";

/// Fixed header byte size (`struct.calcsize("<8s4I")`).
pub const URSSPK01_HEADER_BYTES: usize = 24;

/// Trailing SHA-256 digest footer byte size.
pub const URSSPK01_SHA256_BYTES: usize = 32;

/// Fixed Res2Net branch scale matching `python/train_ursula_uni_speech.py::ECAPA_SCALE`.
pub const URSSPK01_SCALE: usize = 4;

/// Fixed SE-Res2 dilation schedule matching `python/train_ursula_uni_speech.py::ECAPA_DILATIONS`.
pub const URSSPK01_DILATIONS: [usize; 3] = [2, 3, 4];

/// Fixed attentive statistics pooling hidden size matching `EcapaTinyMLX::asp_hidden`.
pub const URSSPK01_ASP_HIDDEN: usize = 128;

/// Exact tensor count in a `URSSPK01` payload (`4 + 3*24 + 4 + 8`).
pub const URSSPK01_TENSOR_COUNT: usize = 88;

const URSSPK01_MAX_N_MELS: u32 = 1024;
const URSSPK01_MAX_CHANNELS: u32 = 4096;
const URSSPK01_MAX_MFA_DIM: u32 = 8192;
const URSSPK01_MAX_EMB_DIM: u32 = 4096;

/// Parsed `<8s4I` header of a `URSSPK01` FP16 speaker encoder binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ursspk01Header {
    pub n_mels: u32,
    pub channels: u32,
    pub mfa_dim: u32,
    pub emb_dim: u32,
}

impl Ursspk01Header {
    /// Validates header dimensions and guards against overflow/unbounded allocation.
    pub fn validate(&self) -> Result<(), String> {
        if self.n_mels == 0 || self.n_mels > URSSPK01_MAX_N_MELS {
            return Err(format!("invalid URSSPK01 n_mels: {}", self.n_mels));
        }
        if self.channels == 0
            || self.channels > URSSPK01_MAX_CHANNELS
            || (self.channels as usize) % URSSPK01_SCALE != 0
        {
            return Err(format!(
                "invalid URSSPK01 channels (must be 1..={URSSPK01_MAX_CHANNELS} and divisible by {URSSPK01_SCALE}): {}",
                self.channels
            ));
        }
        if self.mfa_dim == 0 || self.mfa_dim > URSSPK01_MAX_MFA_DIM {
            return Err(format!("invalid URSSPK01 mfa_dim: {}", self.mfa_dim));
        }
        if self.emb_dim == 0 || self.emb_dim > URSSPK01_MAX_EMB_DIM {
            return Err(format!("invalid URSSPK01 emb_dim: {}", self.emb_dim));
        }
        Ok(())
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.channels as usize / URSSPK01_SCALE
    }

    #[inline]
    pub fn se_dim(&self) -> usize {
        (self.channels as usize / 4).max(16)
    }

    /// Exact number of FP16 scalar weights encoded in the payload.
    pub fn expected_f16_scalars(&self) -> Result<usize, String> {
        self.validate()?;
        let n_mels = self.n_mels as usize;
        let ch = self.channels as usize;
        let mfa = self.mfa_dim as usize;
        let emb = self.emb_dim as usize;
        let width = self.width();
        let se_dim = self.se_dim();
        let asp = URSSPK01_ASP_HIDDEN;
        let n_blocks = URSSPK01_DILATIONS.len();

        let add = |acc: usize, v: usize| -> Result<usize, String> {
            acc.checked_add(v)
                .ok_or_else(|| "URSSPK01 scalar count overflow".to_string())
        };
        let mul = |a: usize, b: usize| -> Result<usize, String> {
            a.checked_mul(b)
                .ok_or_else(|| "URSSPK01 scalar count overflow".to_string())
        };

        let mut n = 0usize;
        // stem + stem_norm
        n = add(n, mul(mul(ch, n_mels)?, 5)?)?;
        n = add(n, mul(ch, 3)?)?;
        // SE-Res2 blocks
        let ch_sq = mul(ch, ch)?;
        let br_scalars = add(mul(mul(width, width)?, 3)?, mul(width, 3)?)?;
        let blk_scalars = {
            let mut b = 0usize;
            b = add(b, add(ch_sq, mul(ch, 3)?)?)?; // pw1 + norm1
            b = add(b, mul(URSSPK01_SCALE - 1, br_scalars)?)?; // branches + branch_norms
            b = add(b, add(ch_sq, mul(ch, 3)?)?)?; // pw2 + norm2
            b = add(b, add(mul(se_dim, ch)?, se_dim)?)?; // se1
            b = add(b, add(mul(ch, se_dim)?, ch)?)?; // se2
            b
        };
        n = add(n, mul(n_blocks, blk_scalars)?)?;
        // mfa + mfa_norm
        n = add(n, mul(mfa, mul(ch, n_blocks)?)?)?;
        n = add(n, mul(mfa, 3)?)?;
        // asp_fc1, asp_fc2, pool_norm, proj
        n = add(n, add(mul(asp, mul(mfa, 3)?)?, asp)?)?;
        n = add(n, add(mul(mfa, asp)?, mfa)?)?;
        n = add(n, mul(mfa, 4)?)?;
        n = add(n, add(mul(emb, mul(mfa, 2)?)?, emb)?)?;
        Ok(n)
    }

    /// Exact byte size of `header + f16 weights` (excluding the 32-byte SHA-256 footer).
    pub fn expected_payload_bytes(&self) -> Result<usize, String> {
        let scalars = self.expected_f16_scalars()?;
        scalars
            .checked_mul(2)
            .and_then(|w| w.checked_add(URSSPK01_HEADER_BYTES))
            .ok_or_else(|| "URSSPK01 byte length overflow".to_string())
    }

    /// Exact total file size including header, FP16 weights, and 32-byte SHA-256 footer.
    pub fn expected_file_bytes(&self) -> Result<usize, String> {
        self.expected_payload_bytes()?
            .checked_add(URSSPK01_SHA256_BYTES)
            .ok_or_else(|| "URSSPK01 file size overflow".to_string())
    }
}

/// Verified, decoded `URSSPK01` (`EcapaTinyMLX`) weight container.
#[derive(Clone, Debug)]
pub struct Ursspk01ModelFile {
    pub header: Ursspk01Header,
    pub payload_sha256: [u8; 32],
    tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
    index: HashMap<String, usize>,
}

impl Ursspk01ModelFile {
    /// Parses and strictly verifies a `URSSPK01` binary buffer byte-for-byte.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < URSSPK01_HEADER_BYTES + URSSPK01_SHA256_BYTES {
            return Err(format!(
                "URSSPK01 binary too short ({} bytes, minimum {})",
                data.len(),
                URSSPK01_HEADER_BYTES + URSSPK01_SHA256_BYTES
            ));
        }

        let payload_end = data.len() - URSSPK01_SHA256_BYTES;
        let payload = &data[..payload_end];
        let mut expected_digest = [0u8; 32];
        expected_digest.copy_from_slice(&data[payload_end..]);
        let actual_digest = osing_sha256(payload);
        if !ct_eq_32(&actual_digest, &expected_digest) {
            return Err("URSSPK01 SHA-256 footer mismatch".to_string());
        }

        if &payload[0..8] != URSSPK01_MAGIC {
            return Err(format!("invalid URSSPK01 magic: {:?}", &payload[0..8]));
        }

        let read_u32 = |off: usize| -> Result<u32, String> {
            let slice = payload
                .get(off..off + 4)
                .ok_or_else(|| format!("URSSPK01 header truncated at offset {off}"))?;
            Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
        };

        let header = Ursspk01Header {
            n_mels: read_u32(8)?,
            channels: read_u32(12)?,
            mfa_dim: read_u32(16)?,
            emb_dim: read_u32(20)?,
        };
        let expected_payload = header.expected_payload_bytes()?;
        if payload.len() != expected_payload {
            return Err(format!(
                "URSSPK01 payload length mismatch: got {} bytes, expected {expected_payload}",
                payload.len()
            ));
        }

        let n_mels = header.n_mels as usize;
        let ch = header.channels as usize;
        let mfa = header.mfa_dim as usize;
        let emb = header.emb_dim as usize;
        let w = header.width();
        let se_dim = header.se_dim();
        let asp = URSSPK01_ASP_HIDDEN;
        let n_blocks = URSSPK01_DILATIONS.len();

        let mut cur = URSSPK01_HEADER_BYTES;
        let mut tensors = Vec::with_capacity(URSSPK01_TENSOR_COUNT);
        let mut index = HashMap::with_capacity(URSSPK01_TENSOR_COUNT);

        let mut read_f16 = |name: String, shape: Vec<usize>| -> Result<(), String> {
            let mut n = 1usize;
            for &d in &shape {
                n = n
                    .checked_mul(d)
                    .ok_or_else(|| format!("URSSPK01 tensor shape overflow: {name}"))?;
            }
            let byte_len = n
                .checked_mul(2)
                .ok_or_else(|| format!("URSSPK01 tensor byte length overflow: {name}"))?;
            let end = cur
                .checked_add(byte_len)
                .ok_or_else(|| format!("URSSPK01 offset overflow: {name}"))?;
            let raw = payload
                .get(cur..end)
                .ok_or_else(|| format!("URSSPK01 unexpected EOF reading tensor {name}"))?;
            let mut vals = Vec::with_capacity(n);
            for (i, chunk) in raw.chunks_exact(2).enumerate() {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                let v = f16_to_f32(bits);
                if !v.is_finite() {
                    return Err(format!(
                        "URSSPK01 non-finite f16 value in tensor {name}[{i}]"
                    ));
                }
                vals.push(v);
            }
            cur = end;
            let pos = tensors.len();
            index.insert(name.clone(), pos);
            tensors.push((name, shape, vals));
            Ok(())
        };

        read_f16("stem.weight".to_string(), vec![ch, n_mels, 5])?;
        read_f16("stem.bias".to_string(), vec![ch])?;
        read_f16("stem_norm.weight".to_string(), vec![ch])?;
        read_f16("stem_norm.bias".to_string(), vec![ch])?;

        for b in 0..n_blocks {
            read_f16(format!("blocks.{b}.pw1.weight"), vec![ch, ch])?;
            read_f16(format!("blocks.{b}.pw1.bias"), vec![ch])?;
            read_f16(format!("blocks.{b}.norm1.weight"), vec![ch])?;
            read_f16(format!("blocks.{b}.norm1.bias"), vec![ch])?;
            for s in 0..(URSSPK01_SCALE - 1) {
                read_f16(format!("blocks.{b}.branches.{s}.weight"), vec![w, w, 3])?;
                read_f16(format!("blocks.{b}.branches.{s}.bias"), vec![w])?;
                read_f16(format!("blocks.{b}.branch_norms.{s}.weight"), vec![w])?;
                read_f16(format!("blocks.{b}.branch_norms.{s}.bias"), vec![w])?;
            }
            read_f16(format!("blocks.{b}.pw2.weight"), vec![ch, ch])?;
            read_f16(format!("blocks.{b}.pw2.bias"), vec![ch])?;
            read_f16(format!("blocks.{b}.norm2.weight"), vec![ch])?;
            read_f16(format!("blocks.{b}.norm2.bias"), vec![ch])?;
            read_f16(format!("blocks.{b}.se1.weight"), vec![se_dim, ch])?;
            read_f16(format!("blocks.{b}.se1.bias"), vec![se_dim])?;
            read_f16(format!("blocks.{b}.se2.weight"), vec![ch, se_dim])?;
            read_f16(format!("blocks.{b}.se2.bias"), vec![ch])?;
        }

        read_f16("mfa.weight".to_string(), vec![mfa, ch * n_blocks])?;
        read_f16("mfa.bias".to_string(), vec![mfa])?;
        read_f16("mfa_norm.weight".to_string(), vec![mfa])?;
        read_f16("mfa_norm.bias".to_string(), vec![mfa])?;

        read_f16("asp_fc1.weight".to_string(), vec![asp, mfa * 3])?;
        read_f16("asp_fc1.bias".to_string(), vec![asp])?;
        read_f16("asp_fc2.weight".to_string(), vec![mfa, asp])?;
        read_f16("asp_fc2.bias".to_string(), vec![mfa])?;
        read_f16("pool_norm.weight".to_string(), vec![mfa * 2])?;
        read_f16("pool_norm.bias".to_string(), vec![mfa * 2])?;
        read_f16("proj.weight".to_string(), vec![emb, mfa * 2])?;
        read_f16("proj.bias".to_string(), vec![emb])?;

        if cur != payload.len() {
            return Err(format!(
                "URSSPK01 trailing bytes: read {cur} != payload {}",
                payload.len()
            ));
        }

        Ok(Self {
            header,
            payload_sha256: actual_digest,
            tensors,
            index,
        })
    }

    /// Reads and strictly verifies a `URSSPK01` binary file from disk.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let bytes = fs::read(p)
            .map_err(|e| format!("failed to read URSSPK01 file '{}': {e}", p.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Returns decoded FP32 weights for `name`, if present.
    #[must_use]
    pub fn tensor_f32(&self, name: &str) -> Option<&[f32]> {
        self.index
            .get(name)
            .and_then(|&i| self.tensors.get(i))
            .map(|t| t.2.as_slice())
    }

    /// Returns tensor shape for `name`, if present.
    #[must_use]
    pub fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.index
            .get(name)
            .and_then(|&i| self.tensors.get(i))
            .map(|t| t.1.as_slice())
    }

    /// Returns tensor names in exact binary serialization order.
    #[must_use]
    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.iter().map(|t| t.0.as_str()).collect()
    }

    /// Returns the total number of decoded tensors.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Returns the lowercase 64-character hex SHA-256 digest of the payload.
    #[must_use]
    pub fn payload_sha256_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for &b in &self.payload_sha256 {
            s.push(b"0123456789abcdef"[(b >> 4) as usize] as char);
            s.push(b"0123456789abcdef"[(b & 0x0f) as usize] as char);
        }
        s
    }

    /// Serializes model header, architecture constants, tensor count, and SHA-256 to JSON.
    #[must_use]
    pub fn metadata_json(&self) -> String {
        format!(
            "{{\"format\":\"URSSPK01\",\"n_mels\":{},\"channels\":{},\"mfa_dim\":{},\"emb_dim\":{},\"scale\":{},\"asp_hidden\":{},\"dilations\":[2,3,4],\"tensor_count\":{},\"payload_sha256\":\"{}\"}}",
            self.header.n_mels,
            self.header.channels,
            self.header.mfa_dim,
            self.header.emb_dim,
            URSSPK01_SCALE,
            URSSPK01_ASP_HIDDEN,
            self.tensors.len(),
            self.payload_sha256_hex(),
        )
    }

    fn required_tensor(&self, name: &str) -> Result<&[f32], String> {
        self.tensor_f32(name)
            .ok_or_else(|| format!("URSSPK01 missing required tensor '{name}'"))
    }

    /// Runs the zero-dependency `EcapaTinyMLX` forward pass on a row-major
    /// `[n_mels, n_frames]` log-mel spectrogram and returns an L2-unit-norm
    /// `[256]` speaker embedding.
    pub fn infer_embedding(
        &self,
        mel_n_by_t: &[f32],
        n_frames: usize,
    ) -> Result<[f32; VOICE_DNA_DIM], String> {
        if self.header.emb_dim as usize != VOICE_DNA_DIM {
            return Err(format!(
                "URSSPK01 emb_dim mismatch: model has {}, expected {VOICE_DNA_DIM}",
                self.header.emb_dim
            ));
        }
        let emb_vec = self.infer_embedding_vec(mel_n_by_t, n_frames)?;
        let mut out = [0.0_f32; VOICE_DNA_DIM];
        if emb_vec.len() != VOICE_DNA_DIM {
            return Err(format!(
                "URSSPK01 output length mismatch: got {}, expected {VOICE_DNA_DIM}",
                emb_vec.len()
            ));
        }
        out.copy_from_slice(&emb_vec);
        Ok(out)
    }

    fn infer_embedding_vec(
        &self,
        mel_n_by_t: &[f32],
        n_frames: usize,
    ) -> Result<Vec<f32>, String> {
        let n_mels = self.header.n_mels as usize;
        let ch = self.header.channels as usize;
        let mfa = self.header.mfa_dim as usize;
        let emb_dim = self.header.emb_dim as usize;
        let width = self.header.width();
        let se_dim = self.header.se_dim();
        let asp = URSSPK01_ASP_HIDDEN;
        let n_blocks = URSSPK01_DILATIONS.len();

        if n_frames == 0 {
            return Err("URSSPK01 infer_embedding requires n_frames > 0".to_string());
        }
        let expected_len = n_mels
            .checked_mul(n_frames)
            .ok_or_else(|| "URSSPK01 mel length overflow".to_string())?;
        if mel_n_by_t.len() != expected_len {
            return Err(format!(
                "URSSPK01 mel length mismatch: got {}, expected {expected_len} ({n_mels}x{n_frames})",
                mel_n_by_t.len()
            ));
        }
        if let Some((idx, &v)) = mel_n_by_t.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(format!("URSSPK01 non-finite mel input at index {idx}: {v}"));
        }

        // Transpose [n_mels, T] -> channels-last [T, n_mels] matching EcapaTinyMLX.
        let mut x_in = vec![0.0_f32; expected_len];
        for m in 0..n_mels {
            let src_row = &mel_n_by_t[m * n_frames..(m + 1) * n_frames];
            for (t, &val) in src_row.iter().enumerate() {
                x_in[t * n_mels + m] = val;
            }
        }

        // Stem: Conv1d(n_mels -> ch, k=5, pad=2) -> LayerNorm -> gelu_approx
        let stem_w = self.required_tensor("stem.weight")?;
        let stem_b = self.required_tensor("stem.bias")?;
        let stem_nw = self.required_tensor("stem_norm.weight")?;
        let stem_nb = self.required_tensor("stem_norm.bias")?;
        let mut x = vec![0.0_f32; n_frames * ch];
        let mut w_k_scratch = vec![0.0_f32; (ch * n_mels).max(width * width)];
        conv1d_same_cl_into(
            &x_in,
            n_frames,
            n_mels,
            ch,
            5,
            1,
            2,
            stem_w,
            stem_b,
            &mut w_k_scratch,
            &mut x,
        );
        layer_norm_inplace(&mut x, n_frames, ch, stem_nw, stem_nb);
        crate::nn::gelu_tanh_inplace(&mut x);

        // 3 SE-Res2Blocks (dilations = [2, 3, 4], scale = 4) with MFA collection.
        let mut mfa_in = vec![0.0_f32; n_frames * ch * n_blocks];
        let mut h = vec![0.0_f32; n_frames * ch];
        let mut h2 = vec![0.0_f32; n_frames * ch];
        let mut branch_in = vec![0.0_f32; n_frames * width];
        let mut sp = vec![0.0_f32; n_frames * width];
        let mut prev_branch = vec![0.0_f32; n_frames * width];
        let mut se_mean = vec![0.0_f32; ch];
        let mut se_hid = vec![0.0_f32; se_dim];
        let mut se_gate = vec![0.0_f32; ch];

        for (b, &dil) in URSSPK01_DILATIONS.iter().enumerate() {
            let pw1_w = self.required_tensor(&format!("blocks.{b}.pw1.weight"))?;
            let pw1_b = self.required_tensor(&format!("blocks.{b}.pw1.bias"))?;
            let n1_w = self.required_tensor(&format!("blocks.{b}.norm1.weight"))?;
            let n1_b = self.required_tensor(&format!("blocks.{b}.norm1.bias"))?;

            // pw1 -> norm1 -> gelu_approx
            crate::nn::linear_frame_major_f32(pw1_w, pw1_b, &x, n_frames, ch, ch, &mut h);
            layer_norm_inplace(&mut h, n_frames, ch, n1_w, n1_b);
            crate::nn::gelu_tanh_inplace(&mut h);

            // Res2 split along channel axis (part 0 passes through untouched).
            for t in 0..n_frames {
                let dst = &mut h2[t * ch..t * ch + width];
                let src = &h[t * ch..t * ch + width];
                dst.copy_from_slice(src);
            }
            for s in 0..(URSSPK01_SCALE - 1) {
                let c_off = (s + 1) * width;
                for t in 0..n_frames {
                    let dst = &mut branch_in[t * width..(t + 1) * width];
                    let src = &h[t * ch + c_off..t * ch + c_off + width];
                    if s == 0 {
                        dst.copy_from_slice(src);
                    } else {
                        let prev = &prev_branch[t * width..(t + 1) * width];
                        for j in 0..width {
                            dst[j] = src[j] + prev[j];
                        }
                    }
                }
                let br_w = self.required_tensor(&format!("blocks.{b}.branches.{s}.weight"))?;
                let br_b = self.required_tensor(&format!("blocks.{b}.branches.{s}.bias"))?;
                let bn_w = self.required_tensor(&format!("blocks.{b}.branch_norms.{s}.weight"))?;
                let bn_b = self.required_tensor(&format!("blocks.{b}.branch_norms.{s}.bias"))?;
                conv1d_same_cl_into(
                    &branch_in,
                    n_frames,
                    width,
                    width,
                    3,
                    dil,
                    dil,
                    br_w,
                    br_b,
                    &mut w_k_scratch,
                    &mut sp,
                );
                layer_norm_inplace(&mut sp, n_frames, width, bn_w, bn_b);
                crate::nn::gelu_tanh_inplace(&mut sp);
                for t in 0..n_frames {
                    let src = &sp[t * width..(t + 1) * width];
                    let dst = &mut h2[t * ch + c_off..t * ch + c_off + width];
                    dst.copy_from_slice(src);
                }
                std::mem::swap(&mut prev_branch, &mut sp);
            }

            // pw2 -> norm2
            let pw2_w = self.required_tensor(&format!("blocks.{b}.pw2.weight"))?;
            let pw2_b = self.required_tensor(&format!("blocks.{b}.pw2.bias"))?;
            let n2_w = self.required_tensor(&format!("blocks.{b}.norm2.weight"))?;
            let n2_b = self.required_tensor(&format!("blocks.{b}.norm2.bias"))?;
            crate::nn::linear_frame_major_f32(pw2_w, pw2_b, &h2, n_frames, ch, ch, &mut h);
            layer_norm_inplace(&mut h, n_frames, ch, n2_w, n2_b);

            // Squeeze-and-Excitation: mean(T) -> se1 -> ReLU -> se2 -> sigmoid
            se_mean.fill(0.0);
            for t in 0..n_frames {
                let row = &h[t * ch..(t + 1) * ch];
                for c in 0..ch {
                    se_mean[c] += row[c];
                }
            }
            let inv_t = 1.0 / n_frames as f32;
            for v in &mut se_mean {
                *v *= inv_t;
            }
            let se1_w = self.required_tensor(&format!("blocks.{b}.se1.weight"))?;
            let se1_b = self.required_tensor(&format!("blocks.{b}.se1.bias"))?;
            let se2_w = self.required_tensor(&format!("blocks.{b}.se2.weight"))?;
            let se2_b = self.required_tensor(&format!("blocks.{b}.se2.bias"))?;
            linear_vec_into(&se_mean, ch, se_dim, se1_w, se1_b, &mut se_hid);
            for v in &mut se_hid {
                *v = v.max(0.0);
            }
            linear_vec_into(&se_hid, se_dim, ch, se2_w, se2_b, &mut se_gate);
            for v in &mut se_gate {
                *v = 1.0 / (1.0 + (-*v).exp());
            }

            // Residual + gated block output; copy into MFA buffer.
            let mfa_stride = ch * n_blocks;
            for t in 0..n_frames {
                let x_row = &mut x[t * ch..(t + 1) * ch];
                let h_row = &h[t * ch..(t + 1) * ch];
                for c in 0..ch {
                    x_row[c] += h_row[c] * se_gate[c];
                }
                let dst = &mut mfa_in[t * mfa_stride + b * ch..t * mfa_stride + (b + 1) * ch];
                dst.copy_from_slice(x_row);
            }
        }

        // MFA projection: Linear(ch * n_blocks -> mfa) -> LayerNorm -> gelu_approx
        let mfa_w = self.required_tensor("mfa.weight")?;
        let mfa_b = self.required_tensor("mfa.bias")?;
        let mfa_nw = self.required_tensor("mfa_norm.weight")?;
        let mfa_nb = self.required_tensor("mfa_norm.bias")?;
        let mut mfa_out = vec![0.0_f32; n_frames * mfa];
        crate::nn::linear_frame_major_f32(
            mfa_w,
            mfa_b,
            &mfa_in,
            n_frames,
            ch * n_blocks,
            mfa,
            &mut mfa_out,
        );
        layer_norm_inplace(&mut mfa_out, n_frames, mfa, mfa_nw, mfa_nb);
        crate::nn::gelu_tanh_inplace(&mut mfa_out);

        // Attentive Statistics Pooling (global mean + std context).
        let inv_t = 1.0 / n_frames as f64;
        let mut mu_g = vec![0.0_f64; mfa];
        for t in 0..n_frames {
            let row = &mfa_out[t * mfa..(t + 1) * mfa];
            for c in 0..mfa {
                mu_g[c] += row[c] as f64;
            }
        }
        for v in &mut mu_g {
            *v *= inv_t;
        }
        let mut var_g = vec![0.0_f64; mfa];
        for t in 0..n_frames {
            let row = &mfa_out[t * mfa..(t + 1) * mfa];
            for c in 0..mfa {
                let d = row[c] as f64 - mu_g[c];
                var_g[c] += d * d;
            }
        }
        let mu_gf: Vec<f32> = mu_g.iter().map(|&v| v as f32).collect();
        let std_gf: Vec<f32> = var_g
            .iter()
            .map(|&v| ((v * inv_t + 1e-6).sqrt()) as f32)
            .collect();

        let asp1_w = self.required_tensor("asp_fc1.weight")?;
        let asp1_b = self.required_tensor("asp_fc1.bias")?;
        let asp2_w = self.required_tensor("asp_fc2.weight")?;
        let asp2_b = self.required_tensor("asp_fc2.bias")?;

        // Fold constant global context [mu_g, std_g] into asp_fc1 bias once instead of per frame,
        // then run both ASP projections as batched frame-major GEMMs (AMX/NEON).
        let mut asp1_w0 = vec![0.0_f32; asp * mfa];
        let mut asp1_bias_ctx = vec![0.0_f32; asp];
        for o in 0..asp {
            let w_row = &asp1_w[o * mfa * 3..(o + 1) * mfa * 3];
            asp1_w0[o * mfa..(o + 1) * mfa].copy_from_slice(&w_row[..mfa]);
            let mut b_acc = asp1_b[o] as f64;
            let w1 = &w_row[mfa..mfa * 2];
            let w2 = &w_row[mfa * 2..mfa * 3];
            for c in 0..mfa {
                b_acc += (w1[c] as f64) * (mu_gf[c] as f64) + (w2[c] as f64) * (std_gf[c] as f64);
            }
            asp1_bias_ctx[o] = b_acc as f32;
        }
        let mut asp_h_all = vec![0.0_f32; n_frames * asp];
        crate::nn::linear_frame_major_f32(
            &asp1_w0,
            &asp1_bias_ctx,
            &mfa_out,
            n_frames,
            mfa,
            asp,
            &mut asp_h_all,
        );
        for v in &mut asp_h_all {
            *v = v.tanh();
        }
        let mut attn = vec![0.0_f32; n_frames * mfa];
        crate::nn::linear_frame_major_f32(
            asp2_w,
            asp2_b,
            &asp_h_all,
            n_frames,
            asp,
            mfa,
            &mut attn,
        );

        // Per-channel softmax over time (axis=1 in [B, T, mfa]) -> weighted mean & std.
        let mut pooled = vec![0.0_f32; mfa * 2];
        let mut w_col = vec![0.0_f64; n_frames];
        for c in 0..mfa {
            let mut max_l = f32::NEG_INFINITY;
            for t in 0..n_frames {
                let lv = attn[t * mfa + c];
                if lv > max_l {
                    max_l = lv;
                }
            }
            let mut sum_e = 0.0_f64;
            for t in 0..n_frames {
                let e = ((attn[t * mfa + c] - max_l) as f64).exp();
                w_col[t] = e;
                sum_e += e;
            }
            let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            let mut w_mu = 0.0_f64;
            for t in 0..n_frames {
                let a = w_col[t] * inv_sum;
                w_col[t] = a;
                w_mu += a * (mfa_out[t * mfa + c] as f64);
            }
            let mut w_var = 0.0_f64;
            for t in 0..n_frames {
                let d = mfa_out[t * mfa + c] as f64 - w_mu;
                w_var += w_col[t] * d * d;
            }
            let w_std = (w_var.max(0.0) + 1e-6).sqrt();
            pooled[c] = w_mu as f32;
            pooled[mfa + c] = w_std as f32;
        }

        let pool_nw = self.required_tensor("pool_norm.weight")?;
        let pool_nb = self.required_tensor("pool_norm.bias")?;
        layer_norm_inplace(&mut pooled, 1, mfa * 2, pool_nw, pool_nb);

        let proj_w = self.required_tensor("proj.weight")?;
        let proj_b = self.required_tensor("proj.bias")?;
        let mut emb = vec![0.0_f32; emb_dim];
        crate::nn::linear_frame_major_f32(proj_w, proj_b, &pooled, 1, mfa * 2, emb_dim, &mut emb);

        // Exact match to _l2_normalize(emb, eps=1e-12).
        let mut sq = 0.0_f64;
        for &v in &emb {
            if !v.is_finite() {
                return Err("URSSPK01 forward pass produced non-finite embedding".to_string());
            }
            let d = v as f64;
            sq += d * d;
        }
        let denom = (sq + 1e-12).sqrt().max(1e-12);
        let inv = 1.0 / denom;
        for v in &mut emb {
            *v = ((*v as f64) * inv) as f32;
            if !v.is_finite() {
                return Err("URSSPK01 normalized embedding is non-finite".to_string());
            }
        }
        Ok(emb)
    }
}

const ECAPA_LN_EPS: f64 = 1e-5;

#[cfg(target_os = "macos")]
const URSSPK01_CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(target_os = "macos")]
const URSSPK01_CBLAS_NO_TRANS: i32 = 111;
#[cfg(target_os = "macos")]
const URSSPK01_CBLAS_TRANS: i32 = 112;
#[cfg(target_os = "macos")]
const URSSPK01_AMX_MIN_MACS: usize = 65_536;

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    #[link_name = "cblas_sgemm$NEWLAPACK"]
    fn ursspk01_cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(target_os = "macos")]
#[inline]
fn try_amx_gemm_nt_accum_f32(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    c: &mut [f32],
) -> bool {
    if m == 0
        || n < 16
        || k < 16
        || m.saturating_mul(n).saturating_mul(k) < URSSPK01_AMX_MIN_MACS
    {
        return false;
    }
    let (Some(a_len), Some(b_len), Some(c_len)) =
        (m.checked_mul(k), n.checked_mul(k), m.checked_mul(n))
    else {
        return false;
    };
    if a.len() != a_len || b.len() != b_len || c.len() != c_len {
        return false;
    }
    let (Ok(m_i), Ok(n_i), Ok(k_i)) =
        (i32::try_from(m), i32::try_from(n), i32::try_from(k))
    else {
        return false;
    };
    // SAFETY: Dimensions verified positive and within `i32::MAX`; exact slice lengths match
    // `a: [m, k]`, `b: [n, k]`, `c: [m, n]` for `CblasRowMajor` (`NoTrans`, `Trans`);
    // `c` is exclusively borrowed and cannot alias `a` or `b`.
    unsafe {
        ursspk01_cblas_sgemm(
            URSSPK01_CBLAS_ROW_MAJOR,
            URSSPK01_CBLAS_NO_TRANS,
            URSSPK01_CBLAS_TRANS,
            m_i,
            n_i,
            k_i,
            1.0,
            a.as_ptr(),
            k_i,
            b.as_ptr(),
            k_i,
            1.0,
            c.as_mut_ptr(),
            n_i,
        );
    }
    true
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n_vec16 = n & !15;
        let n_vec4 = n & !3;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        // SAFETY: `a.len() == b.len() == n`, `n_vec16 <= n_vec4 <= n`, AdvSIMD/NEON mandatory
        // on `aarch64`, and `vld1q_f32` requires only `f32` alignment.
        unsafe {
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut s2 = vdupq_n_f32(0.0);
            let mut s3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i < n_vec16 {
                s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
                s1 = vfmaq_f32(s1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
                s2 = vfmaq_f32(s2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
                s3 = vfmaq_f32(s3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
                i += 16;
            }
            let mut sv = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            while i < n_vec4 {
                sv = vfmaq_f32(sv, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
                i += 4;
            }
            let mut acc = vaddvq_f32(sv);
            while i < n {
                acc += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            acc
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut acc = 0.0_f32;
        for i in 0..n {
            acc += a[i] * b[i];
        }
        acc
    }
}

fn layer_norm_inplace(x: &mut [f32], n_frames: usize, dim: usize, gamma: &[f32], beta: &[f32]) {
    let inv_d = 1.0 / dim as f64;
    for t in 0..n_frames {
        let row = &mut x[t * dim..(t + 1) * dim];
        let mut sum = 0.0_f64;
        for &v in row.iter() {
            sum += v as f64;
        }
        let mean = sum * inv_d;
        let mut var = 0.0_f64;
        for &v in row.iter() {
            let d = v as f64 - mean;
            var += d * d;
        }
        let inv_std = 1.0 / (var * inv_d + ECAPA_LN_EPS).sqrt();
        for c in 0..dim {
            let norm = (row[c] as f64 - mean) * inv_std;
            row[c] = (norm * gamma[c] as f64 + beta[c] as f64) as f32;
        }
    }
}

#[inline]
fn linear_vec_into(
    x: &[f32],
    in_dim: usize,
    out_dim: usize,
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    for o in 0..out_dim {
        out[o] = bias[o] + dot_f32(&weight[o * in_dim..(o + 1) * in_dim], x);
    }
}

/// Accelerated channels-last `Conv1d` with zero-padding (`out [T, c_out]`).
/// Uses per-tap weight packing `[c_out, c_in]` and zero-copy contiguous input slices
/// dispatched to Apple Silicon AMX `cblas_sgemm$NEWLAPACK` (`beta = 1.0`) on macOS,
/// with NEON-vectorized dot products as fallback for small shapes / other platforms.
#[allow(clippy::too_many_arguments)]
fn conv1d_same_cl_into(
    x: &[f32],
    n_frames: usize,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    dilation: usize,
    pad: usize,
    weight: &[f32],
    bias: &[f32],
    w_k_scratch: &mut [f32],
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), n_frames * c_in);
    debug_assert_eq!(weight.len(), c_out * c_in * kernel_size);
    debug_assert_eq!(bias.len(), c_out);
    debug_assert_eq!(out.len(), n_frames * c_out);
    let wk_len = c_out * c_in;
    debug_assert!(w_k_scratch.len() >= wk_len);

    if n_frames == 0 || c_out == 0 {
        return;
    }
    for t in 0..n_frames {
        out[t * c_out..(t + 1) * c_out].copy_from_slice(bias);
    }
    if c_in == 0 || kernel_size == 0 {
        return;
    }

    let w_k = &mut w_k_scratch[..wk_len];
    let n_i = n_frames as isize;

    for k in 0..kernel_size {
        let shift = (k * dilation) as isize - pad as isize;
        let t_start = (-shift).max(0) as usize;
        let t_end = (n_i - shift).min(n_i).max(0) as usize;
        if t_start >= t_end {
            continue;
        }
        let ti_start = (t_start as isize + shift) as usize;
        let m_valid = t_end - t_start;

        // Pack single kernel tap `[c_out, c_in]` contiguously for GEMM/NEON.
        for co in 0..c_out {
            let src_co = &weight[co * c_in * kernel_size..(co + 1) * c_in * kernel_size];
            let dst_co = &mut w_k[co * c_in..(co + 1) * c_in];
            for ci in 0..c_in {
                dst_co[ci] = src_co[ci * kernel_size + k];
            }
        }

        let x_slice = &x[ti_start * c_in..(ti_start + m_valid) * c_in];
        let o_slice = &mut out[t_start * c_out..t_end * c_out];

        #[cfg(target_os = "macos")]
        if try_amx_gemm_nt_accum_f32(x_slice, w_k, m_valid, c_out, c_in, o_slice) {
            continue;
        }

        for tm in 0..m_valid {
            let x_row = &x_slice[tm * c_in..(tm + 1) * c_in];
            let o_row = &mut o_slice[tm * c_out..(tm + 1) * c_out];
            for co in 0..c_out {
                o_row[co] += dot_f32(&w_k[co * c_in..(co + 1) * c_in], x_row);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn synth_voiced_voice(
        sr: u32,
        dur_s: f32,
        f0_hz: f32,
        tilt_exp: f32,
        breath_noise: f32,
        formant_hz: f32,
        syl_hz: f32,
    ) -> Vec<f32> {
        let n = (sr as f32 * dur_s) as usize;
        let mut out = vec![0.0_f32; n];
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut phase = 0.0_f32;
        for (i, sample) in out.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            let f0 = f0_hz * (1.0 + 0.045 * (2.0 * PI * 1.1 * t).sin());
            phase += f0 / sr as f32;
            if phase >= 1.0 {
                phase -= 1.0;
            }
            let mut s = 0.0_f32;
            let max_h = ((sr as f32 * 0.42 / f0) as usize).clamp(1, 24);
            for h in 1..=max_h {
                let fh = h as f32 * f0;
                let df = (fh - formant_hz) / (formant_hz * 0.42);
                let formant_gain = 1.0 + 1.8 * (-df * df).exp();
                let amp = (1.0 / (h as f32).powf(tilt_exp)) * formant_gain;
                s += amp * (2.0 * PI * h as f32 * phase).sin();
            }
            // Deterministic LCG noise for breathiness
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f32 / (1u32 << 31) as f32) * 2.0 - 1.0;
            let env = 0.35 + 0.65 * (0.5 + 0.5 * (2.0 * PI * syl_hz * t).sin()).powf(1.5);
            *sample = (s * 0.14 + noise * breath_noise) * env;
        }
        out
    }

    #[test]
    fn test_nist_sha256_abc_vector() {
        let digest = sha256_bytes(b"abc");
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_ursdna1_binary_roundtrip_and_tamper_rejection() {
        let pcm = synth_voiced_voice(48_000, 2.5, 118.0, 1.35, 0.015, 780.0, 3.2);
        let dna = extract_voice_dna_from_pcm("CaptainGarrick", &pcm, 48_000)
            .expect("extract must succeed");
        let bytes = dna.to_bytes();
        assert!(bytes.len() >= URSDNA1_MIN_BYTES && bytes.len() <= URSDNA1_MAX_BYTES);
        assert_eq!(&bytes[0..8], URSDNA1_MAGIC);

        let decoded = VoiceDNA::from_bytes(&bytes).expect("roundtrip decode must succeed");
        assert_eq!(decoded, dna);
        let json = decoded.to_json();
        assert!(json.contains("\"format\":\"URSDNA1\""));
        assert!(json.contains("\"name\":\"CaptainGarrick\""));

        // Bit-flip tamper inside embedding
        let mut tampered = bytes.clone();
        tampered[200] ^= 0x04;
        assert!(VoiceDNA::from_bytes(&tampered).is_err());

        // Bit-flip tamper inside SHA-256 footer
        let mut bad_footer = bytes.clone();
        let last = bad_footer.len() - 1;
        bad_footer[last] ^= 0x80;
        assert!(VoiceDNA::from_bytes(&bad_footer).is_err());

        // Truncated buffer rejected
        assert!(VoiceDNA::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(VoiceDNA::from_bytes(&bytes[..16]).is_err());

        // NaN payload with valid recomputed SHA-256 must STILL be rejected!
        let mut nan_buf = bytes.clone();
        let f0_off = URSDNA1_HEADER_BYTES + URSDNA1_NAME_LEN_BYTES + dna.name.len();
        nan_buf[f0_off..f0_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let body_end = nan_buf.len() - URSDNA1_SHA256_BYTES;
        let new_hash = sha256_bytes(&nan_buf[..body_end]);
        nan_buf[body_end..].copy_from_slice(&new_hash);
        assert!(VoiceDNA::from_bytes(&nan_buf).is_err());
    }

    #[test]
    fn test_1sample_extract_separates_bass_and_soprano_under_50ms() {
        let sr = 48_000;
        let bass_a = synth_voiced_voice(sr, 5.0, 115.0, 1.45, 0.015, 720.0, 3.0);
        let bass_b = synth_voiced_voice(sr, 3.0, 117.0, 1.42, 0.018, 740.0, 3.6);
        let soprano = synth_voiced_voice(sr, 5.0, 330.0, 0.72, 0.045, 2400.0, 4.4);

        let t0 = Instant::now();
        let dna_bass_a =
            extract_voice_dna_from_pcm("BassA", &bass_a, sr).expect("bass A extract");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("voice_dna extract 5s@48kHz elapsed: {elapsed_ms:.3} ms");
        assert!(
            elapsed_ms < 50.0,
            "extraction took {elapsed_ms:.2} ms (budget < 50 ms)"
        );

        let dna_bass_b =
            extract_voice_dna_from_pcm("BassB", &bass_b, sr).expect("bass B extract");
        let dna_sop =
            extract_voice_dna_from_pcm("Soprano", &soprano, sr).expect("soprano extract");

        assert!(
            (dna_bass_a.f0_median_hz - 115.0).abs() < 12.0,
            "bass f0={} expected ~115 Hz",
            dna_bass_a.f0_median_hz
        );
        assert!(
            (dna_sop.f0_median_hz - 330.0).abs() < 25.0,
            "soprano f0={} expected ~330 Hz",
            dna_sop.f0_median_hz
        );
        assert_ne!(dna_bass_a.closest_singer_id, dna_sop.closest_singer_id);

        let w_sum: f32 = dna_bass_a.blend_weights.iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-3, "blend weights sum={w_sum}");
        let emb_norm = l2_norm(&dna_bass_a.embedding);
        assert!((emb_norm - 1.0).abs() < 1e-3, "embedding norm={emb_norm}");

        let sim_same = dna_bass_a.cosine_similarity(&dna_bass_b);
        let sim_diff = dna_bass_a.cosine_similarity(&dna_sop);
        eprintln!("cosine sim same-voice={sim_same:.4}, bass-vs-soprano={sim_diff:.4}");
        assert!(sim_same > 0.90, "expected same-voice sim > 0.90, got {sim_same}");
        assert!(
            sim_diff + 0.35 < sim_same,
            "expected bass/soprano well separated: same={sim_same}, diff={sim_diff}"
        );
    }

    #[test]
    fn test_blend_child_voice_unit_norm_and_interpolation() {
        let sr = 48_000;
        let p1 = extract_voice_dna_from_pcm(
            "Father",
            &synth_voiced_voice(sr, 2.0, 112.0, 1.4, 0.01, 700.0, 3.0),
            sr,
        )
        .expect("father");
        let p2 = extract_voice_dna_from_pcm(
            "Mother",
            &synth_voiced_voice(sr, 2.0, 290.0, 0.8, 0.03, 2100.0, 4.2),
            sr,
        )
        .expect("mother");

        let child = p1.blend(&p2, 0.5, "Child");
        let norm = l2_norm(&child.embedding);
        assert!((norm - 1.0).abs() < 1e-4, "child embedding norm={norm}");
        assert!(child.f0_median_hz > p1.f0_median_hz && child.f0_median_hz < p2.f0_median_hz);
        assert!(child.centroid_hz > p1.centroid_hz && child.centroid_hz < p2.centroid_hz);
        let w_sum: f32 = child.blend_weights.iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-4, "child blend weight sum={w_sum}");
        let rt = VoiceDNA::from_bytes(&child.to_bytes()).expect("child roundtrip");
        assert_eq!(rt.name, "Child");
    }

    #[test]
    fn test_vocal_physiology_state_transitions() {
        let mut p = VocalPhysiology::default();
        let (_, _, fry0, _, drift0) = p.to_slider_deltas();

        p.apply_event_shout(8.0);
        assert!(p.fatigue > 0.2);
        assert!(p.hoarseness > 0.2);
        assert!(p.adrenaline > 0.5);
        let (breath_sh, tension_sh, fry_sh, pace_sh, _) = p.to_slider_deltas();
        assert!(fry_sh > fry0);
        assert!(breath_sh > 0.15);
        assert!(tension_sh > 0.25);
        assert!(pace_sh > 0.95);

        p.apply_drink_water(1.5);
        assert!(p.hydration > 0.9);

        p.apply_rest(8.0);
        assert!(p.fatigue < 0.05);
        assert!(p.hoarseness < 0.05);
        assert!(p.adrenaline < 0.05);

        p.apply_drink_ale(2.0);
        assert!(p.intoxication > 0.5);
        let (_, _, _, pace_drunk, _) = p.to_slider_deltas();
        assert!(pace_drunk < 0.95);

        p.apply_age_years(50.0);
        assert_eq!(p.age_years, 80.0);
        let (_, _, _, _, drift_old) = p.to_slider_deltas();
        assert!(drift_old < drift0);
    }

    #[test]
    fn test_foreplay_exact_viseme_ids_and_articulation() {
        let cases = [
            ("sil", 0),
            ("sp", 0),
            ("p", 1),
            ("b", 1),
            ("m", 1),
            ("f", 2),
            ("v", 2),
            ("th", 3),
            ("dh", 3),
            ("t", 4),
            ("d", 4),
            ("l", 4),
            ("k", 5),
            ("g", 5),
            ("hh", 5),
            ("ch", 6),
            ("jh", 6),
            ("sh", 6),
            ("zh", 6),
            ("s", 7),
            ("z", 7),
            ("n", 8),
            ("ng", 8),
            ("r", 9),
            ("er", 9),
            ("w", 9),
            ("AA1", 10),
            ("ae0", 10),
            ("ah", 10),
            ("ao", 10),
            ("aw", 10),
            ("ay", 10),
            ("ax", 10),
            ("IY1", 11),
            ("ey", 11),
            ("y", 11),
            ("ih", 12),
            ("eh", 12),
            ("ow", 13),
            ("oy", 13),
            ("uw", 14),
            ("uh", 14),
        ];
        let mut seen = [false; 15];
        for (ph, expected) in cases {
            let id = arpabet_to_foreplay_viseme_id(ph);
            assert_eq!(id, expected, "phoneme {ph:?} mapped to {id}, expected {expected}");
            seen[id as usize] = true;
        }
        assert!(seen.iter().all(|&ok| ok), "every Foreplay ID 0..=14 must be covered");

        let aa = viseme_frame_from_arpabet(0.1, "AA1", 1.0);
        assert!(aa.jaw_open > 0.7);
        let ou = viseme_frame_from_arpabet(0.2, "UW1", 1.0);
        assert!(ou.mouth_pucker > 0.8 && ou.mouth_funnel > 0.4);
        let pp = viseme_frame_from_arpabet(0.3, "P", 1.0);
        assert!(pp.lip_press > 0.8);

        let pcm = synth_voiced_voice(16_000, 0.30, 180.0, 1.0, 0.01, 1200.0, 4.0);
        let spans = [(0.0, 0.1, "P"), (0.1, 0.2, "AA1"), (0.2, 0.3, "UW0")];
        let timeline = extract_viseme_timeline_from_pcm(&pcm, 16_000, 0.02, &spans);
        assert_eq!(timeline.len(), 15);
        assert_eq!(timeline[1].phoneme_id, 1);
        assert_eq!(timeline[6].phoneme_id, 10);
        assert_eq!(timeline[12].phoneme_id, 14);
        let json = visemes_to_json(&timeline);
        assert!(json.starts_with('[') && json.ends_with(']'));
        assert!(json.contains("\"phoneme_id\":10"));
    }

    fn build_synthetic_ursspk01(
        n_mels: u32,
        channels: u32,
        mfa_dim: u32,
        emb_dim: u32,
    ) -> (Vec<u8>, usize) {
        let hdr = Ursspk01Header {
            n_mels,
            channels,
            mfa_dim,
            emb_dim,
        };
        let n_scalars = hdr.expected_f16_scalars().expect("valid test header");
        let mut payload = Vec::with_capacity(URSSPK01_HEADER_BYTES + n_scalars * 2);
        payload.extend_from_slice(URSSPK01_MAGIC);
        payload.extend_from_slice(&n_mels.to_le_bytes());
        payload.extend_from_slice(&channels.to_le_bytes());
        payload.extend_from_slice(&mfa_dim.to_le_bytes());
        payload.extend_from_slice(&emb_dim.to_le_bytes());
        for i in 0..n_scalars {
            let v = ((i % 17) as f32 - 8.0) * 0.125;
            payload.extend_from_slice(&crate::f16::f32_to_f16(v).to_le_bytes());
        }
        let digest = osing_sha256(&payload);
        payload.extend_from_slice(&digest);
        (payload, n_scalars)
    }

    #[test]
    fn test_ursspk01_roundtrip_and_tamper_rejection() {
        let (bytes, n_scalars) = build_synthetic_ursspk01(8, 8, 8, 4);
        let hdr = Ursspk01Header {
            n_mels: 8,
            channels: 8,
            mfa_dim: 8,
            emb_dim: 4,
        };
        assert_eq!(bytes.len(), hdr.expected_file_bytes().expect("file bytes"));
        assert!(n_scalars > 0);

        let model = Ursspk01ModelFile::from_bytes(&bytes).expect("valid URSSPK01 decode");
        assert_eq!(model.header, hdr);
        assert_eq!(model.tensor_count(), URSSPK01_TENSOR_COUNT);
        assert_eq!(model.tensor_shape("stem.weight"), Some(&[8, 8, 5][..]));
        assert_eq!(model.tensor_shape("proj.weight"), Some(&[4, 16][..]));
        assert_eq!(model.tensor_shape("proj.bias"), Some(&[4][..]));
        assert_eq!(
            model.tensor_f32("stem.weight").expect("stem.weight")[0],
            -1.0
        );
        assert_eq!(
            model.tensor_f32("stem.weight").expect("stem.weight")[8],
            0.0
        );
        let meta = model.metadata_json();
        assert!(meta.contains("\"format\":\"URSSPK01\""));
        assert!(meta.contains("\"tensor_count\":88"));

        // Bit-flip payload tamper rejected
        let mut tampered = bytes.clone();
        tampered[URSSPK01_HEADER_BYTES + 10] ^= 0x04;
        assert!(Ursspk01ModelFile::from_bytes(&tampered).is_err());

        // Bit-flip SHA-256 footer rejected
        let mut bad_footer = bytes.clone();
        let last = bad_footer.len() - 1;
        bad_footer[last] ^= 0x01;
        assert!(Ursspk01ModelFile::from_bytes(&bad_footer).is_err());

        // Truncated rejected
        assert!(Ursspk01ModelFile::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(Ursspk01ModelFile::from_bytes(&bytes[..16]).is_err());

        // Bad magic rejected (even with valid recomputed SHA-256)
        let mut bad_magic = bytes.clone();
        bad_magic[0..8].copy_from_slice(b"BADMAGIC");
        let end = bad_magic.len() - URSSPK01_SHA256_BYTES;
        let h = osing_sha256(&bad_magic[..end]);
        bad_magic[end..].copy_from_slice(&h);
        assert!(Ursspk01ModelFile::from_bytes(&bad_magic).is_err());

        // Non-divisible-by-4 channels rejected
        let mut bad_ch = bytes.clone();
        bad_ch[12..16].copy_from_slice(&6u32.to_le_bytes());
        let h = osing_sha256(&bad_ch[..end]);
        bad_ch[end..].copy_from_slice(&h);
        assert!(Ursspk01ModelFile::from_bytes(&bad_ch).is_err());

        // NaN f16 payload rejected even with valid recomputed SHA-256
        let mut nan_buf = bytes.clone();
        nan_buf[URSSPK01_HEADER_BYTES..URSSPK01_HEADER_BYTES + 2]
            .copy_from_slice(&0x7E00u16.to_le_bytes());
        let h = osing_sha256(&nan_buf[..end]);
        nan_buf[end..].copy_from_slice(&h);
        assert!(Ursspk01ModelFile::from_bytes(&nan_buf).is_err());
    }

    #[test]
    fn test_ursspk01_infer_embedding_unit_norm_deterministic_and_distinct() {
        let (bytes, _) = build_synthetic_ursspk01(8, 8, 8, 256);
        let model = Ursspk01ModelFile::from_bytes(&bytes).expect("valid URSSPK01 decode");

        let n_mels = 8usize;
        let n_frames = 12usize;
        let mut mel_a = vec![0.0_f32; n_mels * n_frames];
        let mut mel_b = vec![0.0_f32; n_mels * n_frames];
        for m in 0..n_mels {
            for t in 0..n_frames {
                mel_a[m * n_frames + t] = ((m as f32 * 0.4 + t as f32 * 0.25).sin()) * 0.5;
                mel_b[m * n_frames + t] = ((m as f32 * 0.7 - t as f32 * 0.35).cos()) * 0.8 + 0.3;
            }
        }

        let emb_a1 = model.infer_embedding(&mel_a, n_frames).expect("infer mel_a #1");
        let emb_a2 = model.infer_embedding(&mel_a, n_frames).expect("infer mel_a #2");
        let emb_b = model.infer_embedding(&mel_b, n_frames).expect("infer mel_b");

        assert!(emb_a1.iter().all(|v| v.is_finite()));
        assert!(emb_b.iter().all(|v| v.is_finite()));

        // Deterministic bit-for-bit.
        for i in 0..VOICE_DNA_DIM {
            assert_eq!(emb_a1[i].to_bits(), emb_a2[i].to_bits());
        }

        // L2 unit-norm within 1e-4.
        let norm_a = l2_norm(&emb_a1);
        let norm_b = l2_norm(&emb_b);
        assert!(
            (norm_a - 1.0).abs() < 1e-4,
            "expected unit norm for emb_a, got {norm_a}"
        );
        assert!(
            (norm_b - 1.0).abs() < 1e-4,
            "expected unit norm for emb_b, got {norm_b}"
        );

        // Distinct inputs -> distinct embeddings.
        let mut max_diff = 0.0_f32;
        for i in 0..VOICE_DNA_DIM {
            max_diff = max_diff.max((emb_a1[i] - emb_b[i]).abs());
        }
        assert!(
            max_diff > 1e-4,
            "expected distinct embeddings for distinct inputs, max_diff={max_diff}"
        );

        // Hard error guards.
        assert!(model.infer_embedding(&[], 0).is_err());
        assert!(model.infer_embedding(&mel_a[..mel_a.len() - 1], n_frames).is_err());
        let mut nan_mel = mel_a.clone();
        nan_mel[5] = f32::NAN;
        assert!(model.infer_embedding(&nan_mel, n_frames).is_err());
        let mut inf_mel = mel_a;
        inf_mel[0] = f32::INFINITY;
        assert!(model.infer_embedding(&inf_mel, n_frames).is_err());

        // Non-256 emb_dim rejected cleanly by infer_embedding.
        let (bytes_small, _) = build_synthetic_ursspk01(8, 8, 8, 4);
        let small = Ursspk01ModelFile::from_bytes(&bytes_small).expect("valid small URSSPK01");
        assert!(small.infer_embedding(&vec![0.1; 8 * 4], 4).is_err());
    }

    #[inline]
    fn ecapa_gelu_approx_scalar(x: f32) -> f32 {
        const SQRT_2_OVER_PI: f32 = 0.797_884_6;
        let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
        0.5 * x * (1.0 + inner.tanh())
    }

    #[inline]
    fn linear_vec_scalar(
        x: &[f32],
        in_dim: usize,
        out_dim: usize,
        weight: &[f32],
        bias: &[f32],
        out: &mut [f32],
    ) {
        for o in 0..out_dim {
            let w_row = &weight[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias[o];
            for i in 0..in_dim {
                acc += w_row[i] * x[i];
            }
            out[o] = acc;
        }
    }

    fn linear_frames_scalar(
        x: &[f32],
        n_frames: usize,
        in_dim: usize,
        out_dim: usize,
        weight: &[f32],
        bias: &[f32],
        out: &mut [f32],
    ) {
        for t in 0..n_frames {
            linear_vec_scalar(
                &x[t * in_dim..(t + 1) * in_dim],
                in_dim,
                out_dim,
                weight,
                bias,
                &mut out[t * out_dim..(t + 1) * out_dim],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn conv1d_same_cl_scalar(
        x: &[f32],
        n_frames: usize,
        c_in: usize,
        c_out: usize,
        kernel_size: usize,
        dilation: usize,
        pad: usize,
        weight: &[f32],
        bias: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; n_frames * c_out];
        let t_max = n_frames as isize;
        for t in 0..n_frames {
            let out_row = &mut out[t * c_out..(t + 1) * c_out];
            out_row.copy_from_slice(bias);
            for k in 0..kernel_size {
                let ti = t as isize + (k * dilation) as isize - pad as isize;
                if ti < 0 || ti >= t_max {
                    continue;
                }
                let x_row = &x[ti as usize * c_in..(ti as usize + 1) * c_in];
                for co in 0..c_out {
                    let w_co = &weight[co * c_in * kernel_size..(co + 1) * c_in * kernel_size];
                    let mut acc = 0.0_f32;
                    for ci in 0..c_in {
                        acc += w_co[ci * kernel_size + k] * x_row[ci];
                    }
                    out_row[co] += acc;
                }
            }
        }
        out
    }

    fn infer_embedding_scalar(
        model: &Ursspk01ModelFile,
        mel_n_by_t: &[f32],
        n_frames: usize,
    ) -> [f32; VOICE_DNA_DIM] {
        let n_mels = model.header.n_mels as usize;
        let ch = model.header.channels as usize;
        let mfa = model.header.mfa_dim as usize;
        let emb_dim = model.header.emb_dim as usize;
        let width = model.header.width();
        let se_dim = model.header.se_dim();
        let asp = URSSPK01_ASP_HIDDEN;
        let n_blocks = URSSPK01_DILATIONS.len();

        let mut x_in = vec![0.0_f32; n_mels * n_frames];
        for m in 0..n_mels {
            let src_row = &mel_n_by_t[m * n_frames..(m + 1) * n_frames];
            for (t, &val) in src_row.iter().enumerate() {
                x_in[t * n_mels + m] = val;
            }
        }
        let stem_w = model.required_tensor("stem.weight").unwrap();
        let stem_b = model.required_tensor("stem.bias").unwrap();
        let stem_nw = model.required_tensor("stem_norm.weight").unwrap();
        let stem_nb = model.required_tensor("stem_norm.bias").unwrap();
        let mut x = conv1d_same_cl_scalar(&x_in, n_frames, n_mels, ch, 5, 1, 2, stem_w, stem_b);
        layer_norm_inplace(&mut x, n_frames, ch, stem_nw, stem_nb);
        for v in &mut x {
            *v = ecapa_gelu_approx_scalar(*v);
        }

        let mut mfa_in = vec![0.0_f32; n_frames * ch * n_blocks];
        let mut h = vec![0.0_f32; n_frames * ch];
        let mut h2 = vec![0.0_f32; n_frames * ch];
        let mut branch_in = vec![0.0_f32; n_frames * width];
        let mut prev_branch = vec![0.0_f32; n_frames * width];
        let mut se_mean = vec![0.0_f32; ch];
        let mut se_hid = vec![0.0_f32; se_dim];
        let mut se_gate = vec![0.0_f32; ch];

        for (b, &dil) in URSSPK01_DILATIONS.iter().enumerate() {
            let pw1_w = model.required_tensor(&format!("blocks.{b}.pw1.weight")).unwrap();
            let pw1_b = model.required_tensor(&format!("blocks.{b}.pw1.bias")).unwrap();
            let n1_w = model.required_tensor(&format!("blocks.{b}.norm1.weight")).unwrap();
            let n1_b = model.required_tensor(&format!("blocks.{b}.norm1.bias")).unwrap();
            linear_frames_scalar(&x, n_frames, ch, ch, pw1_w, pw1_b, &mut h);
            layer_norm_inplace(&mut h, n_frames, ch, n1_w, n1_b);
            for v in &mut h {
                *v = ecapa_gelu_approx_scalar(*v);
            }
            for t in 0..n_frames {
                h2[t * ch..t * ch + width].copy_from_slice(&h[t * ch..t * ch + width]);
            }
            for s in 0..(URSSPK01_SCALE - 1) {
                let c_off = (s + 1) * width;
                for t in 0..n_frames {
                    let dst = &mut branch_in[t * width..(t + 1) * width];
                    let src = &h[t * ch + c_off..t * ch + c_off + width];
                    if s == 0 {
                        dst.copy_from_slice(src);
                    } else {
                        let prev = &prev_branch[t * width..(t + 1) * width];
                        for j in 0..width {
                            dst[j] = src[j] + prev[j];
                        }
                    }
                }
                let br_w = model
                    .required_tensor(&format!("blocks.{b}.branches.{s}.weight"))
                    .unwrap();
                let br_b = model
                    .required_tensor(&format!("blocks.{b}.branches.{s}.bias"))
                    .unwrap();
                let bn_w = model
                    .required_tensor(&format!("blocks.{b}.branch_norms.{s}.weight"))
                    .unwrap();
                let bn_b = model
                    .required_tensor(&format!("blocks.{b}.branch_norms.{s}.bias"))
                    .unwrap();
                let mut sp = conv1d_same_cl_scalar(
                    &branch_in, n_frames, width, width, 3, dil, dil, br_w, br_b,
                );
                layer_norm_inplace(&mut sp, n_frames, width, bn_w, bn_b);
                for v in &mut sp {
                    *v = ecapa_gelu_approx_scalar(*v);
                }
                for t in 0..n_frames {
                    h2[t * ch + c_off..t * ch + c_off + width]
                        .copy_from_slice(&sp[t * width..(t + 1) * width]);
                }
                prev_branch.copy_from_slice(&sp);
            }
            let pw2_w = model.required_tensor(&format!("blocks.{b}.pw2.weight")).unwrap();
            let pw2_b = model.required_tensor(&format!("blocks.{b}.pw2.bias")).unwrap();
            let n2_w = model.required_tensor(&format!("blocks.{b}.norm2.weight")).unwrap();
            let n2_b = model.required_tensor(&format!("blocks.{b}.norm2.bias")).unwrap();
            linear_frames_scalar(&h2, n_frames, ch, ch, pw2_w, pw2_b, &mut h);
            layer_norm_inplace(&mut h, n_frames, ch, n2_w, n2_b);

            se_mean.fill(0.0);
            for t in 0..n_frames {
                let row = &h[t * ch..(t + 1) * ch];
                for c in 0..ch {
                    se_mean[c] += row[c];
                }
            }
            let inv_t = 1.0 / n_frames as f32;
            for v in &mut se_mean {
                *v *= inv_t;
            }
            let se1_w = model.required_tensor(&format!("blocks.{b}.se1.weight")).unwrap();
            let se1_b = model.required_tensor(&format!("blocks.{b}.se1.bias")).unwrap();
            let se2_w = model.required_tensor(&format!("blocks.{b}.se2.weight")).unwrap();
            let se2_b = model.required_tensor(&format!("blocks.{b}.se2.bias")).unwrap();
            linear_vec_scalar(&se_mean, ch, se_dim, se1_w, se1_b, &mut se_hid);
            for v in &mut se_hid {
                *v = v.max(0.0);
            }
            linear_vec_scalar(&se_hid, se_dim, ch, se2_w, se2_b, &mut se_gate);
            for v in &mut se_gate {
                *v = 1.0 / (1.0 + (-*v).exp());
            }
            let mfa_stride = ch * n_blocks;
            for t in 0..n_frames {
                let x_row = &mut x[t * ch..(t + 1) * ch];
                let h_row = &h[t * ch..(t + 1) * ch];
                for c in 0..ch {
                    x_row[c] += h_row[c] * se_gate[c];
                }
                mfa_in[t * mfa_stride + b * ch..t * mfa_stride + (b + 1) * ch]
                    .copy_from_slice(x_row);
            }
        }

        let mfa_w = model.required_tensor("mfa.weight").unwrap();
        let mfa_b = model.required_tensor("mfa.bias").unwrap();
        let mfa_nw = model.required_tensor("mfa_norm.weight").unwrap();
        let mfa_nb = model.required_tensor("mfa_norm.bias").unwrap();
        let mut mfa_out = vec![0.0_f32; n_frames * mfa];
        linear_frames_scalar(&mfa_in, n_frames, ch * n_blocks, mfa, mfa_w, mfa_b, &mut mfa_out);
        layer_norm_inplace(&mut mfa_out, n_frames, mfa, mfa_nw, mfa_nb);
        for v in &mut mfa_out {
            *v = ecapa_gelu_approx_scalar(*v);
        }

        let inv_t = 1.0 / n_frames as f64;
        let mut mu_g = vec![0.0_f64; mfa];
        for t in 0..n_frames {
            let row = &mfa_out[t * mfa..(t + 1) * mfa];
            for c in 0..mfa {
                mu_g[c] += row[c] as f64;
            }
        }
        for v in &mut mu_g {
            *v *= inv_t;
        }
        let mut var_g = vec![0.0_f64; mfa];
        for t in 0..n_frames {
            let row = &mfa_out[t * mfa..(t + 1) * mfa];
            for c in 0..mfa {
                let d = row[c] as f64 - mu_g[c];
                var_g[c] += d * d;
            }
        }
        let mu_gf: Vec<f32> = mu_g.iter().map(|&v| v as f32).collect();
        let std_gf: Vec<f32> = var_g
            .iter()
            .map(|&v| ((v * inv_t + 1e-6).sqrt()) as f32)
            .collect();

        let asp1_w = model.required_tensor("asp_fc1.weight").unwrap();
        let asp1_b = model.required_tensor("asp_fc1.bias").unwrap();
        let asp2_w = model.required_tensor("asp_fc2.weight").unwrap();
        let asp2_b = model.required_tensor("asp_fc2.bias").unwrap();
        let mut ctx = vec![0.0_f32; mfa * 3];
        ctx[mfa..mfa * 2].copy_from_slice(&mu_gf);
        ctx[mfa * 2..mfa * 3].copy_from_slice(&std_gf);
        let mut asp_h = vec![0.0_f32; asp];
        let mut attn = vec![0.0_f32; n_frames * mfa];
        for t in 0..n_frames {
            ctx[..mfa].copy_from_slice(&mfa_out[t * mfa..(t + 1) * mfa]);
            linear_vec_scalar(&ctx, mfa * 3, asp, asp1_w, asp1_b, &mut asp_h);
            for v in &mut asp_h {
                *v = v.tanh();
            }
            linear_vec_scalar(
                &asp_h,
                asp,
                mfa,
                asp2_w,
                asp2_b,
                &mut attn[t * mfa..(t + 1) * mfa],
            );
        }

        let mut pooled = vec![0.0_f32; mfa * 2];
        let mut w_col = vec![0.0_f64; n_frames];
        for c in 0..mfa {
            let mut max_l = f32::NEG_INFINITY;
            for t in 0..n_frames {
                max_l = max_l.max(attn[t * mfa + c]);
            }
            let mut sum_e = 0.0_f64;
            for t in 0..n_frames {
                let e = ((attn[t * mfa + c] - max_l) as f64).exp();
                w_col[t] = e;
                sum_e += e;
            }
            let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            let mut w_mu = 0.0_f64;
            for t in 0..n_frames {
                let a = w_col[t] * inv_sum;
                w_col[t] = a;
                w_mu += a * (mfa_out[t * mfa + c] as f64);
            }
            let mut w_var = 0.0_f64;
            for t in 0..n_frames {
                let d = mfa_out[t * mfa + c] as f64 - w_mu;
                w_var += w_col[t] * d * d;
            }
            pooled[c] = w_mu as f32;
            pooled[mfa + c] = (w_var.max(0.0) + 1e-6).sqrt() as f32;
        }
        let pool_nw = model.required_tensor("pool_norm.weight").unwrap();
        let pool_nb = model.required_tensor("pool_norm.bias").unwrap();
        layer_norm_inplace(&mut pooled, 1, mfa * 2, pool_nw, pool_nb);
        let proj_w = model.required_tensor("proj.weight").unwrap();
        let proj_b = model.required_tensor("proj.bias").unwrap();
        let mut emb = vec![0.0_f32; emb_dim];
        linear_vec_scalar(&pooled, mfa * 2, emb_dim, proj_w, proj_b, &mut emb);
        let mut sq = 0.0_f64;
        for &v in &emb {
            let d = v as f64;
            sq += d * d;
        }
        let inv = 1.0 / (sq + 1e-12).sqrt().max(1e-12);
        let mut out = [0.0_f32; VOICE_DNA_DIM];
        for i in 0..VOICE_DNA_DIM {
            out[i] = ((emb[i] as f64) * inv) as f32;
        }
        out
    }

    #[test]
    fn test_ursspk01_fast_matches_scalar_under_1e5() {
        // 1. Small synthetic model (exercises NEON/fallback paths & edge frames).
        for (n_mels, ch, mfa, n_frames) in [(8u32, 8u32, 8u32, 12usize), (80, 256, 512, 64)] {
            let (bytes, _) = build_synthetic_ursspk01(n_mels, ch, mfa, 256);
            let model = Ursspk01ModelFile::from_bytes(&bytes).expect("valid URSSPK01 decode");
            let mut mel = vec![0.0_f32; n_mels as usize * n_frames];
            for m in 0..n_mels as usize {
                for t in 0..n_frames {
                    mel[m * n_frames + t] = ((m as f32 * 0.37 + t as f32 * 0.19).sin()) * 0.6
                        + ((m as f32 * 0.13 - t as f32 * 0.29).cos()) * 0.3;
                }
            }

            let t_sc = Instant::now();
            let emb_scalar = infer_embedding_scalar(&model, &mel, n_frames);
            let scalar_ms = t_sc.elapsed().as_secs_f64() * 1000.0;

            let t_fa = Instant::now();
            let emb_fast = model.infer_embedding(&mel, n_frames).expect("fast infer");
            let fast_ms = t_fa.elapsed().as_secs_f64() * 1000.0;

            let mut max_diff = 0.0_f32;
            for i in 0..VOICE_DNA_DIM {
                max_diff = max_diff.max((emb_fast[i] - emb_scalar[i]).abs());
            }
            eprintln!(
                "URSSPK01 ({n_mels},{ch},{mfa},256) T={n_frames}: scalar={scalar_ms:.2} ms fast={fast_ms:.2} ms ({:.1}x) max_abs_diff={max_diff:.2e}",
                scalar_ms / fast_ms.max(1e-6),
            );
            assert!(
                max_diff < 1e-5,
                "URSSPK01 fast vs scalar drift {max_diff:.3e} >= 1e-5 for ({n_mels},{ch},{mfa}) T={n_frames}"
            );
        }
    }

    #[test]
    fn test_single_source_voice_anchors_natalie2_female_soprano() {
        // Synthetic 304.8 Hz female voice never maps to male tenor 21.
        let (closest, blend_ids, blend_w) =
            project_onto_anchors(304.8, 1750.0, -8.5, 0.20, 0.12, 0.36);
        assert_ne!(closest, 21, "304.8 Hz voice must never map to male tenor 21");
        let w_sum: f32 = blend_w.iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-4, "blend weights sum={w_sum}");
        assert!(blend_ids.iter().all(|&id| (id as usize) < URSULA_ANCHOR_COUNT));

        // If real natalie_2-fresh-middle.wav is present, verify live extraction maps cleanly.
        let real_path = std::path::Path::new(
            "/Users/xmacbookm5/Projects/ursula/auditions/real_ref/natalie_2-fresh-middle.wav",
        );
        if real_path.is_file() {
            let (sr, samples) = crate::wav::read_wav_mono(real_path).expect("read natalie_2 WAV");
            let dna = extract_voice_dna_from_pcm("natalie_2", &samples, sr)
                .expect("extract natalie_2 VoiceDNA");
            eprintln!(
                "natalie_2 real: f0={:.1}Hz cent={:.1}Hz tilt={:.2} breath={:.3} grit={:.3} chest={:.3} closest={} blend={:?}",
                dna.f0_median_hz,
                dna.centroid_hz,
                dna.spectral_tilt_db_oct,
                dna.breathiness,
                dna.grit,
                dna.chest_weight,
                dna.closest_singer_id,
                dna.blend_ids,
            );
            assert_ne!(
                dna.closest_singer_id, 21,
                "real natalie_2-fresh-middle.wav must never map to male tenor 21"
            );
            assert!(
                matches!(dna.closest_singer_id, 0 | 3 | 4 | 6 | 7),
                "expected female SynthV soprano (0/3/4/6/7) for natalie_2-fresh-middle.wav, got {} (blend={:?})",
                dna.closest_singer_id,
                dna.blend_ids,
            );
        }
    }
}
