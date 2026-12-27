//! Strictly causal `Moan-VOX V15` ("ECHOGRAM-Gold") neural-physical vocal engine for Ursula.
//!
//! Zero external crates (`std` only), zero `unwrap()`/`expect()` on untrusted inputs in non-test
//! code, zero real-time heap allocations after model load, and `0` future frames (`5.0 ms` =
//! `240` samples at `48 kHz`).
//!
//! Consolidates:
//! - Zero-dependency `MVX1` FP16/FP32 binary container loader & writer (`Mvx1File`, `Mvx1Writer`)
//! - Zero-allocation `1024`-pt packed-complex Real FFT/IRFFT & exact COLA OLA (`Fft1024`, `ColaOla1024`)
//! - `CausalWavehaxV15` strictly causal streaming ConvNeXt vocoder with `Arc`-shared weights
//! - `LiveVoiceMapperV15` control-to-acoustic feature mapper & `LiveMidiVoiceV15` MIDI voice
//! - High-level helpers [`load_default_v15_paths`] and [`render_live_npc_sequence`]
//!
//! Frozen `MVX1` V15 contract:
//! - `sr = 48_000`, `hop = 240`, `n_fft = 1024`, `n_bins = 513`, `in_dim = 55`
//! - Exact `tanh` GELU, `LayerNorm (eps = 1e-5)`, `g_noise = 0.08 * softplus(noise_head)`
//! - Left-padded causal ring buffers (`0` future frames)
//! - C1-smooth post-GCI burst LUT (`phi_shift = 0.25`) + `2.8σ` soft-clipped Gaussian noise

use core::f64::consts::{PI, TAU};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::Path;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Frozen V15 constants
// ---------------------------------------------------------------------------

pub const MVX1_MAGIC: [u8; 4] = *b"MVX1";
pub const MVX1_VERSION: u32 = 1;

pub const N_FFT: usize = 1024;
pub const N_HALF: usize = 512;
pub const N_BINS: usize = 513;
pub const HOP: usize = 240;
pub const IN_DIM: usize = 55;
pub const NOISE_SCALE: f32 = 0.08;

const SQRT_2_OVER_PI: f32 = 0.797_884_56;
const GELU_COEFF: f32 = 0.044_715;
const LN_EPS: f32 = 1e-5;
const MAX_HARMONICS: usize = 240;
const GCI_LUT_LEN: usize = 4096;
const GCI_PHI_SHIFT: f64 = 0.25;
const GCI_NOISE_SOFT_CLIP_SIGMA: f32 = 2.8;
const F0_MIN_HZ: f64 = 65.0;
const F0_MAX_HZ: f64 = 1100.0;
const MAX_JSON_DEPTH: usize = 64;

/// Clean-room generic singer archetypes (`0..8`).
pub const SINGER_ARCHETYPES: [&str; 8] = [
    "soprano_bright",
    "opera_diva",
    "tenor_rock",
    "baritone_warm",
    "alto_soul",
    "soprano_light",
    "bass_deep",
    "tenor_clear",
];

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON parser & deterministic serializer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum JsonValue {
    Null,
    Bool(bool),
    Uint(u64),
    Number(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Uint(u) => usize::try_from(*u).ok(),
            Self::Number(f) => {
                if f.is_finite() && *f >= 0.0 && f.fract() == 0.0 && *f <= (u64::MAX as f64) {
                    usize::try_from(*f as u64).ok()
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[cfg(test)]
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(f) => Some(*f),
            Self::Uint(u) => Some(*u as f64),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(o) => Some(o),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object().and_then(|m| m.get(key))
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Uint(u) => out.push_str(&u.to_string()),
            Self::Number(f) => {
                if f.is_finite() {
                    out.push_str(&f.to_string());
                } else {
                    out.push_str("null");
                }
            }
            Self::Str(s) => write_json_str(s, out),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(k, out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_json_str(s: &str, out: &mut String) {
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
                let code = c as u32;
                let hex = b"0123456789abcdef";
                out.push_str("\\u00");
                out.push(hex[((code >> 4) & 0xf) as usize] as char);
                out.push(hex[(code & 0xf) as usize] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(input: &'a str) -> Result<JsonValue, String> {
        let mut p = Self { bytes: input.as_bytes(), pos: 0 };
        p.skip_ws();
        let val = p.parse_value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing JSON bytes at offset {}", p.pos));
        }
        Ok(val)
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(format!(
                "expected '{}' at offset {}, found '{}'",
                expected as char, self.pos, b as char
            )),
            None => Err(format!("unexpected EOF expecting '{}'", expected as char)),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.skip_ws();
        let b = self.peek().ok_or_else(|| "unexpected EOF in JSON value".to_string())?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!("unexpected byte '{}' at offset {}", other as char, self.pos)),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        let end = self.pos.checked_add(lit.len()).ok_or_else(|| "literal overflow".to_string())?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "unexpected EOF in JSON literal".to_string())?;
        if slice != lit {
            return Err(format!("invalid JSON literal at offset {}", self.pos));
        }
        self.pos = end;
        Ok(val)
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let end = self.pos.checked_add(4).ok_or_else(|| "unicode escape overflow".to_string())?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated \\u escape".to_string())?;
        let s = std::str::from_utf8(slice).map_err(|_| "invalid \\u escape bytes".to_string())?;
        let code = u16::from_str_radix(s, 16)
            .map_err(|_| format!("invalid hex in \\u escape at offset {}", self.pos))?;
        self.pos = end;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        let mut run_start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'"' {
                if self.pos > run_start {
                    let s = std::str::from_utf8(&self.bytes[run_start..self.pos])
                        .map_err(|e| format!("invalid UTF-8 in JSON string: {e}"))?;
                    out.push_str(s);
                }
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos > run_start {
                    let s = std::str::from_utf8(&self.bytes[run_start..self.pos])
                        .map_err(|e| format!("invalid UTF-8 in JSON string: {e}"))?;
                    out.push_str(s);
                }
                self.pos += 1;
                let esc =
                    self.peek().ok_or_else(|| "unexpected EOF in string escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xd800..=0xdbff).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("missing low surrogate in \\u escape".to_string());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xdc00..=0xdfff).contains(&low) {
                                return Err("invalid low surrogate in \\u escape".to_string());
                            }
                            let combined = 0x10000
                                + (((code as u32) - 0xd800) << 10)
                                + ((low as u32) - 0xdc00);
                            let ch = char::from_u32(combined)
                                .ok_or_else(|| "invalid surrogate scalar".to_string())?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| "invalid \\u scalar".to_string())?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!(
                            "invalid escape '\\{}' at offset {}",
                            other as char, self.pos
                        ));
                    }
                }
                run_start = self.pos;
            } else if b < 0x20 {
                return Err(format!("unescaped control byte at offset {}", self.pos));
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        let mut neg = false;
        let mut is_float = false;

        if self.peek() == Some(b'-') {
            neg = true;
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at offset {start}")),
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid fraction in JSON number at offset {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid exponent in JSON number at offset {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON number".to_string())?;
        if !is_float && !neg {
            if let Ok(u) = s.parse::<u64>() {
                return Ok(JsonValue::Uint(u));
            }
        }
        let f = s.parse::<f64>().map_err(|e| format!("invalid JSON float '{s}': {e}"))?;
        if !f.is_finite() {
            return Err(format!("non-finite JSON number '{s}'"));
        }
        Ok(JsonValue::Number(f))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            let val = self.parse_value(depth)?;
            arr.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MVX1 FP16/FP32 binary container format
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mvx1Error {
    TooShort {
        actual: usize,
        expected: usize,
    },
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u32),
    InvalidHeaderUtf8(String),
    InvalidHeaderJson(String),
    TensorNotFound(String),
    UnsupportedDtype {
        name: String,
        dtype: String,
    },
    TensorOutOfBounds {
        name: String,
        offset: usize,
        nbytes: usize,
        payload_len: usize,
    },
    TensorByteLengthMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },
    ShapeOverflow {
        name: String,
    },
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    InvalidModelKind {
        expected: String,
        actual: String,
    },
    InvalidConfig(String),
    Io(String),
}

impl fmt::Display for Mvx1Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { actual, expected } => {
                write!(f, "MVX1 buffer too short: {actual} bytes (expected at least {expected})")
            }
            Self::InvalidMagic(m) => {
                write!(f, "MVX1 invalid magic: {m:?} (expected b\"MVX1\")")
            }
            Self::UnsupportedVersion(v) => write!(f, "MVX1 unsupported version: {v}"),
            Self::InvalidHeaderUtf8(e) => write!(f, "MVX1 header UTF-8 error: {e}"),
            Self::InvalidHeaderJson(e) => write!(f, "MVX1 header JSON error: {e}"),
            Self::TensorNotFound(name) => write!(f, "MVX1 missing tensor: {name}"),
            Self::UnsupportedDtype { name, dtype } => {
                write!(f, "MVX1 tensor `{name}` has unsupported dtype `{dtype}`")
            }
            Self::TensorOutOfBounds { name, offset, nbytes, payload_len } => write!(
                f,
                "MVX1 tensor `{name}` range {offset}..+{nbytes} exceeds payload length {payload_len}"
            ),
            Self::TensorByteLengthMismatch { name, expected, actual } => write!(
                f,
                "MVX1 tensor `{name}` byte length mismatch: expected {expected}, got {actual}"
            ),
            Self::ShapeOverflow { name } => write!(f, "MVX1 tensor `{name}` shape overflows usize"),
            Self::ShapeMismatch { name, expected, actual } => write!(
                f,
                "MVX1 tensor `{name}` shape mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::InvalidModelKind { expected, actual } => {
                write!(f, "MVX1 model kind mismatch: expected `{expected}`, got `{actual}`")
            }
            Self::InvalidConfig(msg) => write!(f, "MVX1 invalid config: {msg}"),
            Self::Io(msg) => write!(f, "MVX1 I/O error: {msg}"),
        }
    }
}

impl std::error::Error for Mvx1Error {}

#[derive(Debug, Clone)]
pub struct Mvx1TensorMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Debug, Clone)]
pub struct Mvx1Header {
    pub kind: String,
    pub sr: usize,
    pub hop: usize,
    pub n_fft: usize,
    pub n_bins: usize,
    pub n_mels: usize,
    pub tensors: Vec<Mvx1TensorMeta>,
}

/// Exact IEEE-754 binary16 (`u16`) -> binary32 (`f32`) conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f_exp = ((e + 127) as u32) << 23;
            let f_mant = m << 13;
            sign | f_exp | f_mant
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (mant << 13)
        }
    } else {
        let f_exp = (exp + (127 - 15)) << 23;
        let f_mant = mant << 13;
        sign | f_exp | f_mant
    };

    f32::from_bits(out_bits)
}

/// Exact IEEE-754 binary32 (`f32`) -> binary16 (`u16`) conversion (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        return if mant == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((mant >> 13) as u16)
        };
    }
    if exp == 0 {
        return sign;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -14 {
        if unbiased < -25 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = ((-14 - unbiased) as u32) + 13;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = full_mant & mask;
        let mut out = (full_mant >> shift) as u16;
        if rem > half || (rem == half && (out & 1) != 0) {
            out += 1;
        }
        return sign | out;
    }

    let h_exp = (unbiased + 15) as u16;
    let rem = mant & 0x1fff;
    let mut h_mant = (mant >> 13) as u16;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            let next_exp = h_exp + 1;
            if next_exp >= 31 {
                return sign | 0x7c00;
            }
            return sign | (next_exp << 10);
        }
    }
    sign | (h_exp << 10) | h_mant
}

#[inline]
fn align8(n: usize) -> Option<usize> {
    n.checked_add(7).map(|v| v & !7)
}

fn checked_numel(name: &str, shape: &[usize]) -> Result<usize, Mvx1Error> {
    let mut n: usize = 1;
    for &d in shape {
        n = n.checked_mul(d).ok_or_else(|| Mvx1Error::ShapeOverflow { name: name.to_string() })?;
    }
    Ok(n)
}

fn parse_header_usize(obj: &JsonValue, key: &str, default: usize) -> Result<usize, Mvx1Error> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_usize()
            .ok_or_else(|| Mvx1Error::InvalidHeaderJson(format!("field `{key}` must be usize"))),
    }
}

fn parse_header_req_str(obj: &JsonValue, key: &str) -> Result<String, Mvx1Error> {
    obj.get(key)
        .and_then(JsonValue::as_str)
        .map(str::to_string)
        .ok_or_else(|| Mvx1Error::InvalidHeaderJson(format!("missing/invalid string `{key}`")))
}

fn parse_header_req_usize(obj: &JsonValue, key: &str) -> Result<usize, Mvx1Error> {
    obj.get(key)
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| Mvx1Error::InvalidHeaderJson(format!("missing/invalid usize `{key}`")))
}

fn parse_mvx1_header(raw: &JsonValue) -> Result<Mvx1Header, Mvx1Error> {
    if raw.as_object().is_none() {
        return Err(Mvx1Error::InvalidHeaderJson("header must be a JSON object".to_string()));
    }
    let kind = parse_header_req_str(raw, "kind")?;
    let sr = parse_header_usize(raw, "sr", 48_000)?;
    let hop = parse_header_usize(raw, "hop", HOP)?;
    let n_fft = parse_header_usize(raw, "n_fft", N_FFT)?;
    let n_bins = parse_header_usize(raw, "n_bins", N_BINS)?;
    let n_mels = parse_header_usize(raw, "n_mels", 48)?;

    let tensors_arr = raw
        .get("tensors")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| Mvx1Error::InvalidHeaderJson("missing/invalid `tensors` array".to_string()))?;

    let mut tensors = Vec::with_capacity(tensors_arr.len());
    for (idx, item) in tensors_arr.iter().enumerate() {
        if item.as_object().is_none() {
            return Err(Mvx1Error::InvalidHeaderJson(format!(
                "tensors[{idx}] must be an object"
            )));
        }
        let name = parse_header_req_str(item, "name")?;
        let dtype = parse_header_req_str(item, "dtype")?;
        let shape_arr = item.get("shape").and_then(JsonValue::as_array).ok_or_else(|| {
            Mvx1Error::InvalidHeaderJson(format!("tensors[{idx}].shape must be an array"))
        })?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(d.as_usize().ok_or_else(|| {
                Mvx1Error::InvalidHeaderJson(format!("tensors[{idx}].shape dim must be usize"))
            })?);
        }
        let offset = parse_header_req_usize(item, "offset")?;
        let nbytes = parse_header_req_usize(item, "nbytes")?;
        tensors.push(Mvx1TensorMeta { name, dtype, shape, offset, nbytes });
    }

    Ok(Mvx1Header { kind, sr, hop, n_fft, n_bins, n_mels, tensors })
}

/// Parsed, bounds-verified `MVX1` file held in memory.
#[derive(Debug, Clone)]
pub struct Mvx1File {
    header: Mvx1Header,
    raw_header: JsonValue,
    tensor_index: HashMap<String, usize>,
    payload: Vec<u8>,
}

impl Mvx1File {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Mvx1Error> {
        if bytes.len() < 12 {
            return Err(Mvx1Error::TooShort { actual: bytes.len(), expected: 12 });
        }
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != MVX1_MAGIC {
            return Err(Mvx1Error::InvalidMagic(magic));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != MVX1_VERSION {
            return Err(Mvx1Error::UnsupportedVersion(version));
        }
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let header_end = 12usize
            .checked_add(header_len)
            .ok_or(Mvx1Error::TooShort { actual: bytes.len(), expected: usize::MAX })?;
        if header_end > bytes.len() {
            return Err(Mvx1Error::TooShort { actual: bytes.len(), expected: header_end });
        }
        let payload_start = align8(header_end)
            .ok_or(Mvx1Error::TooShort { actual: bytes.len(), expected: usize::MAX })?;
        if payload_start > bytes.len() {
            return Err(Mvx1Error::TooShort { actual: bytes.len(), expected: payload_start });
        }

        let header_str = std::str::from_utf8(&bytes[12..header_end])
            .map_err(|e| Mvx1Error::InvalidHeaderUtf8(e.to_string()))?;
        let raw_header =
            JsonParser::parse(header_str).map_err(Mvx1Error::InvalidHeaderJson)?;
        let header = parse_mvx1_header(&raw_header)?;

        let payload = &bytes[payload_start..];
        let mut tensor_index = HashMap::with_capacity(header.tensors.len());
        for (idx, meta) in header.tensors.iter().enumerate() {
            let elem_bytes: usize = match meta.dtype.as_str() {
                "f16" => 2,
                "f32" => 4,
                other => {
                    return Err(Mvx1Error::UnsupportedDtype {
                        name: meta.name.clone(),
                        dtype: other.to_string(),
                    });
                }
            };
            let numel = checked_numel(&meta.name, &meta.shape)?;
            let expected_nbytes = numel
                .checked_mul(elem_bytes)
                .ok_or_else(|| Mvx1Error::ShapeOverflow { name: meta.name.clone() })?;
            if meta.nbytes != expected_nbytes {
                return Err(Mvx1Error::TensorByteLengthMismatch {
                    name: meta.name.clone(),
                    expected: expected_nbytes,
                    actual: meta.nbytes,
                });
            }
            let end = meta.offset.checked_add(meta.nbytes).ok_or_else(|| {
                Mvx1Error::TensorOutOfBounds {
                    name: meta.name.clone(),
                    offset: meta.offset,
                    nbytes: meta.nbytes,
                    payload_len: payload.len(),
                }
            })?;
            if end > payload.len() {
                return Err(Mvx1Error::TensorOutOfBounds {
                    name: meta.name.clone(),
                    offset: meta.offset,
                    nbytes: meta.nbytes,
                    payload_len: payload.len(),
                });
            }
            tensor_index.insert(meta.name.clone(), idx);
        }

        Ok(Self {
            header,
            raw_header,
            tensor_index,
            payload: payload.to_vec(),
        })
    }

    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, Mvx1Error> {
        let bytes = std::fs::read(path).map_err(|e| Mvx1Error::Io(e.to_string()))?;
        Self::from_bytes(&bytes)
    }

    pub fn header(&self) -> &Mvx1Header {
        &self.header
    }

    pub fn header_usize(&self, key: &str, default: usize) -> Result<usize, Mvx1Error> {
        match self.raw_header.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_usize()
                .ok_or_else(|| Mvx1Error::InvalidConfig(format!("field `{key}` must be usize"))),
        }
    }

    pub fn header_usize_vec(&self, key: &str, default: &[usize]) -> Result<Vec<usize>, Mvx1Error> {
        match self.raw_header.get(key) {
            None => Ok(default.to_vec()),
            Some(v) => {
                let arr = v.as_array().ok_or_else(|| {
                    Mvx1Error::InvalidConfig(format!("field `{key}` must be an array"))
                })?;
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    let u = item.as_usize().ok_or_else(|| {
                        Mvx1Error::InvalidConfig(format!("field `{key}` element must be usize"))
                    })?;
                    out.push(u);
                }
                Ok(out)
            }
        }
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensor_index.contains_key(name)
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&Mvx1TensorMeta> {
        self.tensor_index.get(name).map(|&idx| &self.header.tensors[idx])
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, Mvx1Error> {
        let meta = self
            .tensor_meta(name)
            .ok_or_else(|| Mvx1Error::TensorNotFound(name.to_string()))?;
        let end = meta.offset.checked_add(meta.nbytes).ok_or_else(|| {
            Mvx1Error::TensorOutOfBounds {
                name: meta.name.clone(),
                offset: meta.offset,
                nbytes: meta.nbytes,
                payload_len: self.payload.len(),
            }
        })?;
        let slice = self.payload.get(meta.offset..end).ok_or_else(|| {
            Mvx1Error::TensorOutOfBounds {
                name: meta.name.clone(),
                offset: meta.offset,
                nbytes: meta.nbytes,
                payload_len: self.payload.len(),
            }
        })?;

        match meta.dtype.as_str() {
            "f16" => {
                let mut out = Vec::with_capacity(slice.len() / 2);
                for chunk in slice.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
                Ok(out)
            }
            "f32" => {
                let mut out = Vec::with_capacity(slice.len() / 4);
                for chunk in slice.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Ok(out)
            }
            other => Err(Mvx1Error::UnsupportedDtype {
                name: meta.name.clone(),
                dtype: other.to_string(),
            }),
        }
    }

    pub fn tensor_f32_with_shape(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f32>, Mvx1Error> {
        let meta = self
            .tensor_meta(name)
            .ok_or_else(|| Mvx1Error::TensorNotFound(name.to_string()))?;
        if meta.shape.as_slice() != expected_shape {
            return Err(Mvx1Error::ShapeMismatch {
                name: name.to_string(),
                expected: expected_shape.to_vec(),
                actual: meta.shape.clone(),
            });
        }
        self.tensor_f32(name)
    }

    pub fn tensor_f16_with_shape(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<u16>, Mvx1Error> {
        let meta = self
            .tensor_meta(name)
            .ok_or_else(|| Mvx1Error::TensorNotFound(name.to_string()))?;
        if meta.shape.as_slice() != expected_shape {
            return Err(Mvx1Error::ShapeMismatch {
                name: name.to_string(),
                expected: expected_shape.to_vec(),
                actual: meta.shape.clone(),
            });
        }
        let end = meta.offset.checked_add(meta.nbytes).ok_or_else(|| {
            Mvx1Error::TensorOutOfBounds {
                name: meta.name.clone(),
                offset: meta.offset,
                nbytes: meta.nbytes,
                payload_len: self.payload.len(),
            }
        })?;
        let slice = self.payload.get(meta.offset..end).ok_or_else(|| {
            Mvx1Error::TensorOutOfBounds {
                name: meta.name.clone(),
                offset: meta.offset,
                nbytes: meta.nbytes,
                payload_len: self.payload.len(),
            }
        })?;
        match meta.dtype.as_str() {
            "f16" => {
                let mut out = Vec::with_capacity(slice.len() / 2);
                for chunk in slice.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
                Ok(out)
            }
            "f32" => {
                let mut out = Vec::with_capacity(slice.len() / 4);
                for chunk in slice.chunks_exact(4) {
                    out.push(f32_to_f16(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])));
                }
                Ok(out)
            }
            other => Err(Mvx1Error::UnsupportedDtype {
                name: meta.name.clone(),
                dtype: other.to_string(),
            }),
        }
    }
}

/// Deterministic writer for valid 8-byte aligned `MVX1` binary blobs.
pub struct Mvx1Writer {
    header_map: BTreeMap<String, JsonValue>,
    tensors: Vec<Mvx1TensorMeta>,
    payload: Vec<u8>,
}

impl Mvx1Writer {
    pub fn new(kind: &str) -> Self {
        let mut header_map = BTreeMap::new();
        header_map.insert("kind".to_string(), JsonValue::Str(kind.to_string()));
        header_map.insert("sr".to_string(), JsonValue::Uint(48_000));
        header_map.insert("hop".to_string(), JsonValue::Uint(HOP as u64));
        header_map.insert("n_fft".to_string(), JsonValue::Uint(N_FFT as u64));
        header_map.insert("n_bins".to_string(), JsonValue::Uint(N_BINS as u64));
        header_map.insert("n_mels".to_string(), JsonValue::Uint(48));
        Self { header_map, tensors: Vec::new(), payload: Vec::new() }
    }

    pub fn set_meta_usize(&mut self, key: &str, value: usize) {
        self.header_map.insert(key.to_string(), JsonValue::Uint(value as u64));
    }

    pub fn set_meta_usize_vec(&mut self, key: &str, values: &[usize]) {
        let arr = values.iter().map(|&v| JsonValue::Uint(v as u64)).collect();
        self.header_map.insert(key.to_string(), JsonValue::Array(arr));
    }

    fn pad_payload_to_8(&mut self) {
        while self.payload.len() % 8 != 0 {
            self.payload.push(0);
        }
    }

    pub fn add_f16(&mut self, name: &str, shape: &[usize], data: &[f32]) -> Result<(), Mvx1Error> {
        let numel = checked_numel(name, shape)?;
        if data.len() != numel {
            return Err(Mvx1Error::TensorByteLengthMismatch {
                name: name.to_string(),
                expected: numel * 2,
                actual: data.len() * 2,
            });
        }
        self.pad_payload_to_8();
        let offset = self.payload.len();
        self.payload.reserve(data.len() * 2);
        for &v in data {
            self.payload.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        self.tensors.push(Mvx1TensorMeta {
            name: name.to_string(),
            dtype: "f16".to_string(),
            shape: shape.to_vec(),
            offset,
            nbytes: data.len() * 2,
        });
        Ok(())
    }

    pub fn add_f32(&mut self, name: &str, shape: &[usize], data: &[f32]) -> Result<(), Mvx1Error> {
        let numel = checked_numel(name, shape)?;
        if data.len() != numel {
            return Err(Mvx1Error::TensorByteLengthMismatch {
                name: name.to_string(),
                expected: numel * 4,
                actual: data.len() * 4,
            });
        }
        self.pad_payload_to_8();
        let offset = self.payload.len();
        self.payload.reserve(data.len() * 4);
        for &v in data {
            self.payload.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push(Mvx1TensorMeta {
            name: name.to_string(),
            dtype: "f32".to_string(),
            shape: shape.to_vec(),
            offset,
            nbytes: data.len() * 4,
        });
        Ok(())
    }

    pub fn finish(mut self) -> Result<Vec<u8>, Mvx1Error> {
        let tensors_json: Vec<JsonValue> = self
            .tensors
            .into_iter()
            .map(|t| {
                let mut m = BTreeMap::new();
                m.insert("name".to_string(), JsonValue::Str(t.name));
                m.insert("dtype".to_string(), JsonValue::Str(t.dtype));
                m.insert(
                    "shape".to_string(),
                    JsonValue::Array(t.shape.into_iter().map(|d| JsonValue::Uint(d as u64)).collect()),
                );
                m.insert("offset".to_string(), JsonValue::Uint(t.offset as u64));
                m.insert("nbytes".to_string(), JsonValue::Uint(t.nbytes as u64));
                JsonValue::Object(m)
            })
            .collect();
        self.header_map.insert("tensors".to_string(), JsonValue::Array(tensors_json));

        let mut header_str = String::new();
        JsonValue::Object(self.header_map).write_json(&mut header_str);
        let header_bytes = header_str.as_bytes();
        let header_len = u32::try_from(header_bytes.len())
            .map_err(|_| Mvx1Error::InvalidConfig("header exceeds u32".to_string()))?;

        let header_end = 12usize
            .checked_add(header_bytes.len())
            .ok_or_else(|| Mvx1Error::InvalidConfig("header length overflow".to_string()))?;
        let payload_start = align8(header_end)
            .ok_or_else(|| Mvx1Error::InvalidConfig("header alignment overflow".to_string()))?;

        let mut out = Vec::with_capacity(payload_start + self.payload.len());
        out.extend_from_slice(&MVX1_MAGIC);
        out.extend_from_slice(&MVX1_VERSION.to_le_bytes());
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.resize(payload_start, 0u8);
        out.extend_from_slice(&self.payload);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Zero-allocation 1024-pt Real FFT / IRFFT & exact COLA OLA (hop = 240)
// ---------------------------------------------------------------------------

/// Precomputed 1024-point Real FFT / IRFFT engine with zero runtime allocations.
#[derive(Clone)]
pub struct Fft1024 {
    bitrev: [u16; N_HALF],
    tw512_re: [f32; N_HALF / 2],
    tw512_im: [f32; N_HALF / 2],
    unpack_re: [f32; N_HALF / 2],
    unpack_im: [f32; N_HALF / 2],
    hann: [f32; N_FFT],
    ola_denom: [f32; HOP],
    ola_inv_denom: [f32; HOP],
    buf_re: [f32; N_HALF],
    buf_im: [f32; N_HALF],
    time_scratch: [f32; N_FFT],
}

impl Default for Fft1024 {
    fn default() -> Self {
        Self::new()
    }
}

impl Fft1024 {
    pub fn new() -> Self {
        let mut bitrev = [0u16; N_HALF];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..9 {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            *slot = r as u16;
        }

        let mut tw512_re = [0.0f32; N_HALF / 2];
        let mut tw512_im = [0.0f32; N_HALF / 2];
        for k in 0..(N_HALF / 2) {
            let angle = -TAU * (k as f64) / (N_HALF as f64);
            tw512_re[k] = angle.cos() as f32;
            tw512_im[k] = angle.sin() as f32;
        }

        let mut unpack_re = [0.0f32; N_HALF / 2];
        let mut unpack_im = [0.0f32; N_HALF / 2];
        for k in 0..(N_HALF / 2) {
            let angle = -TAU * (k as f64) / (N_FFT as f64);
            unpack_re[k] = angle.cos() as f32;
            unpack_im[k] = angle.sin() as f32;
        }

        let mut hann = [0.0f32; N_FFT];
        let mut hann_f64 = [0.0f64; N_FFT];
        for n in 0..N_FFT {
            let w = 0.5 - 0.5 * (TAU * (n as f64) / (N_FFT as f64)).cos();
            hann_f64[n] = w;
            hann[n] = w as f32;
        }

        let mut ola_denom = [0.0f32; HOP];
        let mut ola_inv_denom = [0.0f32; HOP];
        for s in 0..HOP {
            let mut sum = 0.0f64;
            let mut idx = s;
            while idx < N_FFT {
                let w = hann_f64[idx];
                sum += w * w;
                idx += HOP;
            }
            ola_denom[s] = sum as f32;
            ola_inv_denom[s] = (1.0 / sum.max(1e-12)) as f32;
        }

        Self {
            bitrev,
            tw512_re,
            tw512_im,
            unpack_re,
            unpack_im,
            hann,
            ola_denom,
            ola_inv_denom,
            buf_re: [0.0; N_HALF],
            buf_im: [0.0; N_HALF],
            time_scratch: [0.0; N_FFT],
        }
    }

    #[inline]
    pub fn hann_window(&self) -> &[f32; N_FFT] {
        &self.hann
    }

    #[inline]
    pub fn ola_denom_240(&self) -> &[f32; HOP] {
        &self.ola_denom
    }

    #[inline]
    pub fn ola_inv_denom_240(&self) -> &[f32; HOP] {
        &self.ola_inv_denom
    }

    #[inline]
    fn fft512_forward_inplace(&mut self) {
        let re = &mut self.buf_re;
        let im = &mut self.buf_im;

        let mut i = 0;
        while i < N_HALF {
            let r0 = re[i];
            let i0 = im[i];
            let r1 = re[i + 1];
            let i1 = im[i + 1];
            re[i] = r0 + r1;
            im[i] = i0 + i1;
            re[i + 1] = r0 - r1;
            im[i + 1] = i0 - i1;
            i += 2;
        }

        let mut half = 2usize;
        let mut step = N_HALF / 4;
        while half < N_HALF {
            let m = half << 1;
            let mut base = 0usize;
            while base < N_HALF {
                for j in 0..half {
                    let tw_idx = j * step;
                    let wr = self.tw512_re[tw_idx];
                    let wi = self.tw512_im[tw_idx];

                    let a = base + j;
                    let b = a + half;
                    let br = re[b];
                    let bi = im[b];
                    let tr = wr * br - wi * bi;
                    let ti = wr * bi + wi * br;

                    let ar = re[a];
                    let ai = im[a];
                    re[a] = ar + tr;
                    im[a] = ai + ti;
                    re[b] = ar - tr;
                    im[b] = ai - ti;
                }
                base += m;
            }
            half = m;
            step >>= 1;
        }
    }

    #[inline]
    fn unpack_rfft(&self, out_re: &mut [f32; N_BINS], out_im: &mut [f32; N_BINS]) {
        let z0_re = self.buf_re[0];
        let z0_im = self.buf_im[0];
        out_re[0] = z0_re + z0_im;
        out_im[0] = 0.0;
        out_re[N_HALF] = z0_re - z0_im;
        out_im[N_HALF] = 0.0;

        out_re[N_HALF / 2] = self.buf_re[N_HALF / 2];
        out_im[N_HALF / 2] = -self.buf_im[N_HALF / 2];

        for k in 1..(N_HALF / 2) {
            let m = N_HALF - k;
            let zk_re = self.buf_re[k];
            let zk_im = self.buf_im[k];
            let zm_re = self.buf_re[m];
            let zm_im = self.buf_im[m];

            let e_re = 0.5 * (zk_re + zm_re);
            let e_im = 0.5 * (zk_im - zm_im);
            let o_re = 0.5 * (zk_im + zm_im);
            let o_im = 0.5 * (zm_re - zk_re);

            let wr = self.unpack_re[k];
            let wi = self.unpack_im[k];
            let t_re = wr * o_re - wi * o_im;
            let t_im = wr * o_im + wi * o_re;

            out_re[k] = e_re + t_re;
            out_im[k] = e_im + t_im;
            out_re[m] = e_re - t_re;
            out_im[m] = t_im - e_im;
        }
    }

    pub fn rfft_1024(
        &mut self,
        input: &[f32; N_FFT],
        out_re: &mut [f32; N_BINS],
        out_im: &mut [f32; N_BINS],
    ) {
        for i in 0..N_HALF {
            let src = self.bitrev[i] as usize;
            self.buf_re[i] = input[src * 2];
            self.buf_im[i] = input[src * 2 + 1];
        }
        self.fft512_forward_inplace();
        self.unpack_rfft(out_re, out_im);
    }

    pub fn windowed_rfft_1024(
        &mut self,
        input: &[f32; N_FFT],
        out_re: &mut [f32; N_BINS],
        out_im: &mut [f32; N_BINS],
    ) {
        for i in 0..N_FFT {
            self.time_scratch[i] = input[i] * self.hann[i];
        }
        for i in 0..N_HALF {
            let src = self.bitrev[i] as usize;
            self.buf_re[i] = self.time_scratch[src * 2];
            self.buf_im[i] = self.time_scratch[src * 2 + 1];
        }
        self.fft512_forward_inplace();
        self.unpack_rfft(out_re, out_im);
    }

    pub fn irfft_1024(
        &mut self,
        in_re: &[f32; N_BINS],
        in_im: &[f32; N_BINS],
        out: &mut [f32; N_FFT],
    ) {
        let z0_re = 0.5 * (in_re[0] + in_re[N_HALF]);
        let z0_im = 0.5 * (in_re[0] - in_re[N_HALF]);
        self.time_scratch[0] = z0_re;
        self.time_scratch[N_HALF] = -z0_im;

        self.time_scratch[N_HALF / 2] = in_re[N_HALF / 2];
        self.time_scratch[N_HALF + N_HALF / 2] = in_im[N_HALF / 2];

        for k in 1..(N_HALF / 2) {
            let m = N_HALF - k;
            let xk_re = in_re[k];
            let xk_im = in_im[k];
            let xm_re = in_re[m];
            let xm_im = in_im[m];

            let e_re = 0.5 * (xk_re + xm_re);
            let e_im = 0.5 * (xk_im - xm_im);
            let d_re = 0.5 * (xk_re - xm_re);
            let d_im = 0.5 * (xk_im + xm_im);

            let wr = self.unpack_re[k];
            let wi = self.unpack_im[k];
            let o_re = wr * d_re + wi * d_im;
            let o_im = wr * d_im - wi * d_re;

            self.time_scratch[k] = e_re - o_im;
            self.time_scratch[N_HALF + k] = -(e_im + o_re);

            self.time_scratch[m] = e_re + o_im;
            self.time_scratch[N_HALF + m] = e_im - o_re;
        }

        for i in 0..N_HALF {
            let src = self.bitrev[i] as usize;
            self.buf_re[i] = self.time_scratch[src];
            self.buf_im[i] = self.time_scratch[N_HALF + src];
        }

        self.fft512_forward_inplace();

        const INV_HALF: f32 = 1.0 / (N_HALF as f32);
        for k in 0..N_HALF {
            out[k * 2] = self.buf_re[k] * INV_HALF;
            out[k * 2 + 1] = -self.buf_im[k] * INV_HALF;
        }
    }
}

/// Zero-allocation streaming exact COLA Overlap-Add accumulator (`n_fft = 1024`, `hop = 240`).
#[derive(Clone)]
pub struct ColaOla1024 {
    acc: [f32; N_FFT],
}

impl Default for ColaOla1024 {
    fn default() -> Self {
        Self::new()
    }
}

impl ColaOla1024 {
    pub fn new() -> Self {
        Self { acc: [0.0; N_FFT] }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.acc.fill(0.0);
    }

    #[inline]
    pub fn push_frame(
        &mut self,
        frame: &[f32; N_FFT],
        win: &[f32; N_FFT],
        inv_denom: &[f32; HOP],
        out_240: &mut [f32; HOP],
    ) {
        for i in 0..N_FFT {
            self.acc[i] += frame[i] * win[i];
        }
        for i in 0..HOP {
            let s = self.acc[i] * inv_denom[i];
            out_240[i] = if s.is_finite() && s.abs() >= 1e-30 { s } else { 0.0 };
        }
        self.acc.copy_within(HOP..N_FFT, 0);
        self.acc[N_FFT - HOP..N_FFT].fill(0.0);
    }

    #[inline]
    pub fn flush_zeros(&mut self, inv_denom: &[f32; HOP], out_240: &mut [f32; HOP]) {
        for i in 0..HOP {
            let s = self.acc[i] * inv_denom[i];
            out_240[i] = if s.is_finite() && s.abs() >= 1e-30 { s } else { 0.0 };
        }
        self.acc.copy_within(HOP..N_FFT, 0);
        self.acc[N_FFT - HOP..N_FFT].fill(0.0);
    }
}

/// Offline centered exact COLA iSTFT matching MLX `STFTProcessor.istft`.
pub fn istft_offline_centered(
    fft: &mut Fft1024,
    re_frames: &[[f32; N_BINS]],
    im_frames: &[[f32; N_BINS]],
) -> Vec<f32> {
    let t = re_frames.len().min(im_frames.len());
    if t < 2 {
        return Vec::new();
    }
    let out_len = (t - 1) * HOP + N_FFT;
    let mut acc = vec![0.0f64; out_len];
    let mut denom = vec![0.0f64; out_len];
    let mut frame = [0.0f32; N_FFT];
    let win = *fft.hann_window();

    for m in 0..t {
        fft.irfft_1024(&re_frames[m], &im_frames[m], &mut frame);
        let start = m * HOP;
        for i in 0..N_FFT {
            let w = win[i] as f64;
            acc[start + i] += (frame[i] as f64) * w;
            denom[start + i] += w * w;
        }
    }

    let pad = N_FFT / 2;
    let valid_len = (t - 1) * HOP;
    let mut out = Vec::with_capacity(valid_len);
    for i in 0..valid_len {
        let d = denom[pad + i].max(1e-6);
        out.push((acc[pad + i] / d) as f32);
    }
    out
}

// ---------------------------------------------------------------------------
// Math & SIMD kernels
// ---------------------------------------------------------------------------

#[inline(always)]
fn gelu_tanh_f32(x: f32) -> f32 {
    let inner = SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline(always)]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn layer_norm_inplace(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    let n = x.len();
    debug_assert_eq!(n, weight.len());
    debug_assert_eq!(n, bias.len());
    let inv_n = 1.0 / (n as f32);

    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v;
    }
    let mean = sum * inv_n;

    let mut var = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var * inv_n + eps).sqrt();

    for i in 0..n {
        x[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

enum DenseMatrix {
    #[cfg(target_arch = "aarch64")]
    F16 { data: Vec<u16>, rows: usize, cols: usize },
    F32(Vec<f32>),
}

impl DenseMatrix {
    fn load(file: &Mvx1File, name: &str, rows: usize, cols: usize) -> Result<Self, Mvx1Error> {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("fp16") {
            let data = file.tensor_f16_with_shape(name, &[rows, cols])?;
            return Ok(Self::F16 { data, rows, cols });
        }
        let data = file.tensor_f32_with_shape(name, &[rows, cols])?;
        Ok(Self::F32(data))
    }

    #[inline]
    fn matvec_add_bias(&self, bias: &[f32], x: &[f32], out: &mut [f32]) {
        match self {
            #[cfg(target_arch = "aarch64")]
            Self::F16 { data, rows, cols } => {
                if out.len() != *rows
                    || bias.len() != *rows
                    || x.len() != *cols
                    || data.len() != rows.saturating_mul(*cols)
                {
                    debug_assert!(false, "DenseMatrix::F16 shape mismatch");
                    return;
                }
                // SAFETY: `fp16` feature verified at load time and slice lengths verified above.
                unsafe {
                    matvec_f16w_f32a_neon(
                        data.as_ptr(),
                        bias.as_ptr(),
                        x.as_ptr(),
                        out.as_mut_ptr(),
                        *rows,
                        *cols,
                    );
                }
            }
            Self::F32(data) => matvec_add_bias(data, bias, x, out),
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn matvec_f16w_f32a_neon(
    w_ptr: *const u16,
    b_ptr: *const f32,
    x_ptr: *const f32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
) {
    use core::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vcvt_f32_f16, vdupq_n_f32, vfmaq_f32, vget_high_f16, vget_low_f16,
        vld1_u16, vld1q_f32, vld1q_u16, vreinterpret_f16_u16, vreinterpretq_f16_u16,
    };

    let cols8 = cols & !7;
    let cols4 = cols & !3;
    let rows4 = rows & !3;

    let mut r = 0usize;
    while r < rows4 {
        let w0 = unsafe { w_ptr.add(r * cols) };
        let w1 = unsafe { w_ptr.add((r + 1) * cols) };
        let w2 = unsafe { w_ptr.add((r + 2) * cols) };
        let w3 = unsafe { w_ptr.add((r + 3) * cols) };

        let mut a0_0 = vdupq_n_f32(0.0);
        let mut a0_1 = vdupq_n_f32(0.0);
        let mut a1_0 = vdupq_n_f32(0.0);
        let mut a1_1 = vdupq_n_f32(0.0);
        let mut a2_0 = vdupq_n_f32(0.0);
        let mut a2_1 = vdupq_n_f32(0.0);
        let mut a3_0 = vdupq_n_f32(0.0);
        let mut a3_1 = vdupq_n_f32(0.0);

        let mut c = 0usize;
        while c < cols8 {
            let xv0 = unsafe { vld1q_f32(x_ptr.add(c)) };
            let xv1 = unsafe { vld1q_f32(x_ptr.add(c + 4)) };

            let h0 = unsafe { vreinterpretq_f16_u16(vld1q_u16(w0.add(c))) };
            a0_0 = vfmaq_f32(a0_0, vcvt_f32_f16(vget_low_f16(h0)), xv0);
            a0_1 = vfmaq_f32(a0_1, vcvt_f32_f16(vget_high_f16(h0)), xv1);

            let h1 = unsafe { vreinterpretq_f16_u16(vld1q_u16(w1.add(c))) };
            a1_0 = vfmaq_f32(a1_0, vcvt_f32_f16(vget_low_f16(h1)), xv0);
            a1_1 = vfmaq_f32(a1_1, vcvt_f32_f16(vget_high_f16(h1)), xv1);

            let h2 = unsafe { vreinterpretq_f16_u16(vld1q_u16(w2.add(c))) };
            a2_0 = vfmaq_f32(a2_0, vcvt_f32_f16(vget_low_f16(h2)), xv0);
            a2_1 = vfmaq_f32(a2_1, vcvt_f32_f16(vget_high_f16(h2)), xv1);

            let h3 = unsafe { vreinterpretq_f16_u16(vld1q_u16(w3.add(c))) };
            a3_0 = vfmaq_f32(a3_0, vcvt_f32_f16(vget_low_f16(h3)), xv0);
            a3_1 = vfmaq_f32(a3_1, vcvt_f32_f16(vget_high_f16(h3)), xv1);
            c += 8;
        }

        if c < cols4 {
            let xv0 = unsafe { vld1q_f32(x_ptr.add(c)) };
            a0_0 = unsafe { vfmaq_f32(a0_0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w0.add(c)))), xv0) };
            a1_0 = unsafe { vfmaq_f32(a1_0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w1.add(c)))), xv0) };
            a2_0 = unsafe { vfmaq_f32(a2_0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w2.add(c)))), xv0) };
            a3_0 = unsafe { vfmaq_f32(a3_0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w3.add(c)))), xv0) };
            c += 4;
        }

        let mut s0 = vaddvq_f32(vaddq_f32(a0_0, a0_1));
        let mut s1 = vaddvq_f32(vaddq_f32(a1_0, a1_1));
        let mut s2 = vaddvq_f32(vaddq_f32(a2_0, a2_1));
        let mut s3 = vaddvq_f32(vaddq_f32(a3_0, a3_1));

        while c < cols {
            let xc = unsafe { *x_ptr.add(c) };
            s0 += f16_to_f32(unsafe { *w0.add(c) }) * xc;
            s1 += f16_to_f32(unsafe { *w1.add(c) }) * xc;
            s2 += f16_to_f32(unsafe { *w2.add(c) }) * xc;
            s3 += f16_to_f32(unsafe { *w3.add(c) }) * xc;
            c += 1;
        }

        unsafe {
            *out_ptr.add(r) = s0 + *b_ptr.add(r);
            *out_ptr.add(r + 1) = s1 + *b_ptr.add(r + 1);
            *out_ptr.add(r + 2) = s2 + *b_ptr.add(r + 2);
            *out_ptr.add(r + 3) = s3 + *b_ptr.add(r + 3);
        }
        r += 4;
    }

    while r < rows {
        let wr = unsafe { w_ptr.add(r * cols) };
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c < cols8 {
            let h = unsafe { vreinterpretq_f16_u16(vld1q_u16(wr.add(c))) };
            a0 = unsafe { vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h)), vld1q_f32(x_ptr.add(c))) };
            a1 = unsafe { vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(x_ptr.add(c + 4))) };
            c += 8;
        }
        if c < cols4 {
            a0 = unsafe { vfmaq_f32(a0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(wr.add(c)))), vld1q_f32(x_ptr.add(c))) };
            c += 4;
        }
        let mut s = vaddvq_f32(vaddq_f32(a0, a1));
        while c < cols {
            s += f16_to_f32(unsafe { *wr.add(c) }) * unsafe { *x_ptr.add(c) };
            c += 1;
        }
        unsafe {
            *out_ptr.add(r) = s + *b_ptr.add(r);
        }
        r += 1;
    }
}

#[inline]
fn matvec_add_bias(w: &[f32], bias: &[f32], x: &[f32], out: &mut [f32]) {
    let rows = out.len();
    let cols = x.len();
    if bias.len() != rows || w.len() != rows.saturating_mul(cols) {
        debug_assert!(false, "matvec_add_bias shape mismatch");
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slice lengths are verified above (`w.len() == rows * cols`, `bias.len() == rows`,
        // `out.len() == rows`, `x.len() == cols`), so all pointer offsets remain strictly in bounds.
        unsafe {
            matvec_add_bias_neon(w.as_ptr(), bias.as_ptr(), x.as_ptr(), out.as_mut_ptr(), rows, cols);
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    matvec_add_bias_scalar(w, bias, x, out);
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn matvec_add_bias_neon(
    w_ptr: *const f32,
    b_ptr: *const f32,
    x_ptr: *const f32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
) {
    use core::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let cols8 = cols & !7;
    let cols4 = cols & !3;
    let rows4 = rows & !3;

    let mut r = 0usize;
    while r < rows4 {
        let w0 = unsafe { w_ptr.add(r * cols) };
        let w1 = unsafe { w_ptr.add((r + 1) * cols) };
        let w2 = unsafe { w_ptr.add((r + 2) * cols) };
        let w3 = unsafe { w_ptr.add((r + 3) * cols) };

        let mut a0_0 = unsafe { vdupq_n_f32(0.0) };
        let mut a0_1 = unsafe { vdupq_n_f32(0.0) };
        let mut a1_0 = unsafe { vdupq_n_f32(0.0) };
        let mut a1_1 = unsafe { vdupq_n_f32(0.0) };
        let mut a2_0 = unsafe { vdupq_n_f32(0.0) };
        let mut a2_1 = unsafe { vdupq_n_f32(0.0) };
        let mut a3_0 = unsafe { vdupq_n_f32(0.0) };
        let mut a3_1 = unsafe { vdupq_n_f32(0.0) };

        let mut c = 0usize;
        while c < cols8 {
            let xv0 = unsafe { vld1q_f32(x_ptr.add(c)) };
            let xv1 = unsafe { vld1q_f32(x_ptr.add(c + 4)) };

            a0_0 = unsafe { vfmaq_f32(a0_0, vld1q_f32(w0.add(c)), xv0) };
            a0_1 = unsafe { vfmaq_f32(a0_1, vld1q_f32(w0.add(c + 4)), xv1) };
            a1_0 = unsafe { vfmaq_f32(a1_0, vld1q_f32(w1.add(c)), xv0) };
            a1_1 = unsafe { vfmaq_f32(a1_1, vld1q_f32(w1.add(c + 4)), xv1) };
            a2_0 = unsafe { vfmaq_f32(a2_0, vld1q_f32(w2.add(c)), xv0) };
            a2_1 = unsafe { vfmaq_f32(a2_1, vld1q_f32(w2.add(c + 4)), xv1) };
            a3_0 = unsafe { vfmaq_f32(a3_0, vld1q_f32(w3.add(c)), xv0) };
            a3_1 = unsafe { vfmaq_f32(a3_1, vld1q_f32(w3.add(c + 4)), xv1) };
            c += 8;
        }

        if c < cols4 {
            let xv0 = unsafe { vld1q_f32(x_ptr.add(c)) };
            a0_0 = unsafe { vfmaq_f32(a0_0, vld1q_f32(w0.add(c)), xv0) };
            a1_0 = unsafe { vfmaq_f32(a1_0, vld1q_f32(w1.add(c)), xv0) };
            a2_0 = unsafe { vfmaq_f32(a2_0, vld1q_f32(w2.add(c)), xv0) };
            a3_0 = unsafe { vfmaq_f32(a3_0, vld1q_f32(w3.add(c)), xv0) };
            c += 4;
        }

        let mut s0 = unsafe { vaddvq_f32(vaddq_f32(a0_0, a0_1)) };
        let mut s1 = unsafe { vaddvq_f32(vaddq_f32(a1_0, a1_1)) };
        let mut s2 = unsafe { vaddvq_f32(vaddq_f32(a2_0, a2_1)) };
        let mut s3 = unsafe { vaddvq_f32(vaddq_f32(a3_0, a3_1)) };

        while c < cols {
            let xc = unsafe { *x_ptr.add(c) };
            s0 += unsafe { *w0.add(c) } * xc;
            s1 += unsafe { *w1.add(c) } * xc;
            s2 += unsafe { *w2.add(c) } * xc;
            s3 += unsafe { *w3.add(c) } * xc;
            c += 1;
        }

        unsafe {
            *out_ptr.add(r) = s0 + *b_ptr.add(r);
            *out_ptr.add(r + 1) = s1 + *b_ptr.add(r + 1);
            *out_ptr.add(r + 2) = s2 + *b_ptr.add(r + 2);
            *out_ptr.add(r + 3) = s3 + *b_ptr.add(r + 3);
        }
        r += 4;
    }

    while r < rows {
        let wr = unsafe { w_ptr.add(r * cols) };
        let mut a0 = unsafe { vdupq_n_f32(0.0) };
        let mut a1 = unsafe { vdupq_n_f32(0.0) };
        let mut c = 0usize;
        while c < cols8 {
            a0 = unsafe { vfmaq_f32(a0, vld1q_f32(wr.add(c)), vld1q_f32(x_ptr.add(c))) };
            a1 = unsafe { vfmaq_f32(a1, vld1q_f32(wr.add(c + 4)), vld1q_f32(x_ptr.add(c + 4))) };
            c += 8;
        }
        if c < cols4 {
            a0 = unsafe { vfmaq_f32(a0, vld1q_f32(wr.add(c)), vld1q_f32(x_ptr.add(c))) };
            c += 4;
        }
        let mut s = unsafe { vaddvq_f32(vaddq_f32(a0, a1)) };
        while c < cols {
            s += unsafe { *wr.add(c) * *x_ptr.add(c) };
            c += 1;
        }
        unsafe {
            *out_ptr.add(r) = s + *b_ptr.add(r);
        }
        r += 1;
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn matvec_add_bias_scalar(w: &[f32], bias: &[f32], x: &[f32], out: &mut [f32]) {
    let rows = out.len();
    let cols = x.len();
    let cols4 = cols & !3;
    let rows4 = rows & !3;

    let mut r = 0usize;
    while r < rows4 {
        let w0 = &w[r * cols..(r + 1) * cols];
        let w1 = &w[(r + 1) * cols..(r + 2) * cols];
        let w2 = &w[(r + 2) * cols..(r + 3) * cols];
        let w3 = &w[(r + 3) * cols..(r + 4) * cols];

        let (mut a0_0, mut a0_1, mut a0_2, mut a0_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a1_0, mut a1_1, mut a1_2, mut a1_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a2_0, mut a2_1, mut a2_2, mut a2_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a3_0, mut a3_1, mut a3_2, mut a3_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let mut c = 0usize;
        while c < cols4 {
            let (x0, x1, x2, x3) = (x[c], x[c + 1], x[c + 2], x[c + 3]);
            a0_0 += w0[c] * x0;
            a0_1 += w0[c + 1] * x1;
            a0_2 += w0[c + 2] * x2;
            a0_3 += w0[c + 3] * x3;
            a1_0 += w1[c] * x0;
            a1_1 += w1[c + 1] * x1;
            a1_2 += w1[c + 2] * x2;
            a1_3 += w1[c + 3] * x3;
            a2_0 += w2[c] * x0;
            a2_1 += w2[c + 1] * x1;
            a2_2 += w2[c + 2] * x2;
            a2_3 += w2[c + 3] * x3;
            a3_0 += w3[c] * x0;
            a3_1 += w3[c + 1] * x1;
            a3_2 += w3[c + 2] * x2;
            a3_3 += w3[c + 3] * x3;
            c += 4;
        }
        let mut s0 = (a0_0 + a0_1) + (a0_2 + a0_3);
        let mut s1 = (a1_0 + a1_1) + (a1_2 + a1_3);
        let mut s2 = (a2_0 + a2_1) + (a2_2 + a2_3);
        let mut s3 = (a3_0 + a3_1) + (a3_2 + a3_3);
        while c < cols {
            let xc = x[c];
            s0 += w0[c] * xc;
            s1 += w1[c] * xc;
            s2 += w2[c] * xc;
            s3 += w3[c] * xc;
            c += 1;
        }
        out[r] = s0 + bias[r];
        out[r + 1] = s1 + bias[r + 1];
        out[r + 2] = s2 + bias[r + 2];
        out[r + 3] = s3 + bias[r + 3];
        r += 4;
    }
    while r < rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let mut s = 0.0f32;
        for c in 0..cols {
            s += wr[c] * x[c];
        }
        out[r] = s + bias[r];
        r += 1;
    }
}

#[inline]
fn fma_slice(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len();
    if a.len() != n || b.len() != n {
        debug_assert!(false, "fma_slice shape mismatch");
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vfmaq_f32, vld1q_f32, vst1q_f32};
        let n4 = n & !3;
        let mut i = 0usize;
        while i < n4 {
            // SAFETY: `i + 4 <= n` and all three slices have length `n`.
            unsafe {
                let d = vld1q_f32(dst.as_ptr().add(i));
                let av = vld1q_f32(a.as_ptr().add(i));
                let bv = vld1q_f32(b.as_ptr().add(i));
                vst1q_f32(dst.as_mut_ptr().add(i), vfmaq_f32(d, av, bv));
            }
            i += 4;
        }
        while i < n {
            dst[i] += a[i] * b[i];
            i += 1;
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        dst[i] += a[i] * b[i];
    }
}

#[derive(Clone, Debug)]
struct FastGaussRng {
    state: u64,
    spare: f32,
    has_spare: bool,
}

impl FastGaussRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed },
            spare: 0.0,
            has_spare: false,
        }
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 32) as u32
    }

    #[inline]
    fn next_gauss(&mut self) -> f32 {
        if self.has_spare {
            self.has_spare = false;
            return self.spare;
        }
        loop {
            let u = (self.next_u32() as f32) * (2.0 / 4_294_967_296.0) - 1.0;
            let v = (self.next_u32() as f32) * (2.0 / 4_294_967_296.0) - 1.0;
            let s = u * u + v * v;
            if s > 1e-12 && s < 1.0 {
                let mul = (-2.0 * s.ln() / s).sqrt();
                self.spare = v * mul;
                self.has_spare = true;
                return u * mul;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CausalWavehaxV15 (Arc-shared read-only weights for dense 16+ NPC voices)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CausalWavehaxConfig {
    pub sr: usize,
    pub hop: usize,
    pub n_fft: usize,
    pub n_bins: usize,
    pub in_dim: usize,
    pub channels: usize,
    pub kernel_size: usize,
    pub dilations: Vec<usize>,
    pub mlp_mult: usize,
    pub spec_conv_kernel: usize,
}

struct CausalBlockWeights {
    dilation: usize,
    kernel_size: usize,
    ring_len: usize,
    /// Transposed depthwise weights `[K, C]` (`k = 0` oldest, `k = K - 1` current `t`).
    dw_weight_kc: Vec<f32>,
    dw_bias: Vec<f32>,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    pw1_w: DenseMatrix,
    pw1_b: Vec<f32>,
    pw2_w: DenseMatrix,
    pw2_b: Vec<f32>,
    gamma: Vec<f32>,
}

#[derive(Clone)]
struct CausalBlockState {
    write_pos: usize,
    ring: Vec<f32>,
}

struct SpecSmoothHead {
    kernel: Vec<f32>,
    bias: f32,
}

impl SpecSmoothHead {
    #[inline]
    fn apply_residual(&self, buf: &mut [f32; N_BINS], scratch: &mut [f32; N_BINS]) {
        let k = self.kernel.len();
        let r = k / 2;
        for i in 0..N_BINS {
            let mut acc = self.bias;
            for j in 0..k {
                let idx = (i as isize + j as isize - r as isize).clamp(0, (N_BINS - 1) as isize)
                    as usize;
                acc += buf[idx] * self.kernel[j];
            }
            scratch[i] = buf[i] + acc;
        }
        buf.copy_from_slice(scratch);
    }
}

struct CausalWavehaxWeights {
    cfg: CausalWavehaxConfig,
    feat_mean: Vec<f32>,
    feat_inv_std: Vec<f32>,
    in_proj_w: DenseMatrix,
    in_proj_b: Vec<f32>,
    in_norm_w: Vec<f32>,
    in_norm_b: Vec<f32>,
    blocks: Vec<CausalBlockWeights>,
    out_norm_w: Vec<f32>,
    out_norm_b: Vec<f32>,
    harm_re_w: DenseMatrix,
    harm_re_b: Vec<f32>,
    harm_im_w: DenseMatrix,
    harm_im_b: Vec<f32>,
    noise_w: DenseMatrix,
    noise_b: Vec<f32>,
    gci_w: Option<Vec<f32>>,
    gci_b: f32,
    spec_smooth_re: Option<SpecSmoothHead>,
    spec_smooth_im: Option<SpecSmoothHead>,
    spec_smooth_noise: Option<SpecSmoothHead>,
    inv_sqrt_k: [f32; MAX_HARMONICS + 1],
    gci_env_lut: Vec<f32>,
}

/// Strictly causal streaming `CausalWavehaxV15` neural-physical vocoder (`0` RT heap allocs).
///
/// Model weights are stored behind an `Arc`, so cloning 16+ concurrent NPC voices shares a single
/// L3-hot copy of the network weights while giving each voice independent causal ring buffers,
/// phase/OLA state, and deterministic PRNG.
#[derive(Clone)]
pub struct CausalWavehaxV15 {
    weights: Arc<CausalWavehaxWeights>,
    block_states: Vec<CausalBlockState>,

    // Pre-allocated RT scratch buffers
    x_norm: Vec<f32>,
    h_buf: Vec<f32>,
    tmp_c: Vec<f32>,
    mlp_buf: Vec<f32>,
    y_re_buf: [f32; N_BINS],
    y_im_buf: [f32; N_BINS],
    spec_scratch: [f32; N_BINS],
    h_re_buf: [f32; N_BINS],
    h_im_buf: [f32; N_BINS],
    n_re_buf: [f32; N_BINS],
    n_im_buf: [f32; N_BINS],
    ifft_frame: [f32; N_FFT],

    // Streaming harmonic & pitch-synchronous GCI noise prior state
    h_win_buf: [f32; N_FFT],
    n_win_buf: [f32; N_FFT],
    phase_rad: f64,
    prev_f0_hz: f64,
    prev_vuv: f32,
    prev_gci_mod: f32,
    jitter_lp: f64,
    rng: FastGaussRng,

    fft: Fft1024,
    ola: ColaOla1024,
}

impl CausalWavehaxV15 {
    pub fn from_mvx1(file: &Mvx1File) -> Result<Self, Mvx1Error> {
        let hdr = file.header();
        if hdr.kind != "causal_wavehax_v15" {
            return Err(Mvx1Error::InvalidModelKind {
                expected: "causal_wavehax_v15".to_string(),
                actual: hdr.kind.clone(),
            });
        }
        if hdr.n_fft != N_FFT || hdr.hop != HOP || hdr.n_bins != N_BINS {
            return Err(Mvx1Error::InvalidConfig(format!(
                "expected n_fft={N_FFT}, hop={HOP}, n_bins={N_BINS}; got n_fft={}, hop={}, n_bins={}",
                hdr.n_fft, hdr.hop, hdr.n_bins
            )));
        }

        let in_dim = file.header_usize("in_dim", IN_DIM)?;
        let channels = file.header_usize("channels", 192)?;
        let kernel_size = file.header_usize("kernel_size", 5)?;
        let dilations = file.header_usize_vec("dilations", &[1, 2, 4, 8, 1, 2, 4, 8])?;
        let mlp_mult = file.header_usize("mlp_mult", 2)?;
        let spec_conv_kernel = file.header_usize("spec_conv_kernel", 0)?;

        if in_dim < 50
            || in_dim > 512
            || channels == 0
            || channels > 1024
            || kernel_size == 0
            || kernel_size > 64
            || mlp_mult == 0
            || mlp_mult > 16
            || dilations.is_empty()
            || dilations.len() > 32
            || dilations.iter().any(|&d| d == 0 || d > 64)
            || spec_conv_kernel > 33
        {
            return Err(Mvx1Error::InvalidConfig(
                "invalid or out-of-bounds dimensions/dilations in causal_wavehax_v15 header"
                    .to_string(),
            ));
        }

        let feat_mean = file.tensor_f32_with_shape("feat_mean", &[in_dim])?;
        let feat_std = file.tensor_f32_with_shape("feat_std", &[in_dim])?;
        let feat_inv_std: Vec<f32> = feat_std.iter().map(|&s| 1.0 / s.abs().max(1e-6)).collect();

        let in_proj_w = DenseMatrix::load(file, "in_proj.weight", channels, in_dim)?;
        let in_proj_b = file.tensor_f32_with_shape("in_proj.bias", &[channels])?;
        let in_norm_w = file.tensor_f32_with_shape("in_norm.weight", &[channels])?;
        let in_norm_b = file.tensor_f32_with_shape("in_norm.bias", &[channels])?;

        let hidden = channels
            .checked_mul(mlp_mult)
            .ok_or_else(|| Mvx1Error::InvalidConfig("channels * mlp_mult overflow".to_string()))?;

        let mut blocks = Vec::with_capacity(dilations.len());
        let mut block_states = Vec::with_capacity(dilations.len());
        for (i, &d) in dilations.iter().enumerate() {
            let raw_dw = file.tensor_f32_with_shape(
                &format!("blocks.{i}.dwconv.weight"),
                &[channels, kernel_size],
            )?;
            let mut dw_weight_kc = vec![0.0f32; kernel_size * channels];
            for c in 0..channels {
                for k in 0..kernel_size {
                    dw_weight_kc[k * channels + c] = raw_dw[c * kernel_size + k];
                }
            }
            let dw_bias =
                file.tensor_f32_with_shape(&format!("blocks.{i}.dwconv.bias"), &[channels])?;
            let norm_w =
                file.tensor_f32_with_shape(&format!("blocks.{i}.norm.weight"), &[channels])?;
            let norm_b =
                file.tensor_f32_with_shape(&format!("blocks.{i}.norm.bias"), &[channels])?;
            let pw1_w =
                DenseMatrix::load(file, &format!("blocks.{i}.pw1.weight"), hidden, channels)?;
            let pw1_b = file.tensor_f32_with_shape(&format!("blocks.{i}.pw1.bias"), &[hidden])?;
            let pw2_w =
                DenseMatrix::load(file, &format!("blocks.{i}.pw2.weight"), channels, hidden)?;
            let pw2_b = file.tensor_f32_with_shape(&format!("blocks.{i}.pw2.bias"), &[channels])?;
            let gamma = file.tensor_f32_with_shape(&format!("blocks.{i}.gamma"), &[channels])?;

            let ring_len = (kernel_size - 1) * d + 1;
            blocks.push(CausalBlockWeights {
                dilation: d,
                kernel_size,
                ring_len,
                dw_weight_kc,
                dw_bias,
                norm_w,
                norm_b,
                pw1_w,
                pw1_b,
                pw2_w,
                pw2_b,
                gamma,
            });
            block_states.push(CausalBlockState {
                write_pos: 0,
                ring: vec![0.0f32; ring_len * channels],
            });
        }

        let out_norm_w = file.tensor_f32_with_shape("out_norm.weight", &[channels])?;
        let out_norm_b = file.tensor_f32_with_shape("out_norm.bias", &[channels])?;
        let harm_re_w = DenseMatrix::load(file, "harm_re_head.weight", N_BINS, channels)?;
        let harm_re_b = file.tensor_f32_with_shape("harm_re_head.bias", &[N_BINS])?;
        let harm_im_w = DenseMatrix::load(file, "harm_im_head.weight", N_BINS, channels)?;
        let harm_im_b = file.tensor_f32_with_shape("harm_im_head.bias", &[N_BINS])?;
        let noise_w = DenseMatrix::load(file, "noise_head.weight", N_BINS, channels)?;
        let noise_b = file.tensor_f32_with_shape("noise_head.bias", &[N_BINS])?;

        let (gci_w, gci_b) = if file.has_tensor("gci_head.weight") {
            let w = file.tensor_f32_with_shape("gci_head.weight", &[1, channels])?;
            let b = file.tensor_f32_with_shape("gci_head.bias", &[1])?;
            (Some(w), b[0])
        } else {
            (None, 0.0)
        };

        let load_spec_head = |prefix: &str| -> Result<Option<SpecSmoothHead>, Mvx1Error> {
            let w_name = format!("{prefix}.weight");
            if !file.has_tensor(&w_name) {
                return Ok(None);
            }
            let kernel = file.tensor_f32(&w_name)?;
            let b_name = format!("{prefix}.bias");
            let bias = if file.has_tensor(&b_name) {
                file.tensor_f32(&b_name)?.first().copied().unwrap_or(0.0)
            } else {
                0.0
            };
            Ok(Some(SpecSmoothHead { kernel, bias }))
        };

        let spec_smooth_re = load_spec_head("harm_re_spec_conv")?;
        let spec_smooth_im = load_spec_head("harm_im_spec_conv")?;
        let spec_smooth_noise = load_spec_head("noise_spec_conv")?;

        let mut inv_sqrt_k = [0.0f32; MAX_HARMONICS + 1];
        for (k, slot) in inv_sqrt_k.iter_mut().enumerate().skip(1) {
            *slot = 1.0 / (k as f32).sqrt();
        }

        // Exact unit-RMS LUT of C1-smooth post-GCI burst envelope (phi_shift = 0.25).
        let mut gci_raw = vec![0.0f64; GCI_LUT_LEN];
        let mut ms = 0.0f64;
        for (i, slot) in gci_raw.iter_mut().enumerate() {
            let u = (i as f64) / (GCI_LUT_LEN as f64);
            let rise = 0.5 - 0.5 * (PI * (u / 0.08).clamp(0.0, 1.0)).cos();
            let tail = 0.5 - 0.5 * (PI * ((1.0 - u) / 0.10).clamp(0.0, 1.0)).cos();
            let decay = (-(u - 0.04).max(0.0) / 0.14).exp();
            let e = 0.15 + 2.20 * rise * tail * decay;
            *slot = e;
            ms += e * e;
        }
        let inv_rms = 1.0 / (ms / (GCI_LUT_LEN as f64)).sqrt();
        let gci_env_lut: Vec<f32> = gci_raw.iter().map(|&v| (v * inv_rms) as f32).collect();

        let cfg = CausalWavehaxConfig {
            sr: hdr.sr,
            hop: hdr.hop,
            n_fft: hdr.n_fft,
            n_bins: hdr.n_bins,
            in_dim,
            channels,
            kernel_size,
            dilations,
            mlp_mult,
            spec_conv_kernel,
        };

        let weights = Arc::new(CausalWavehaxWeights {
            cfg,
            feat_mean,
            feat_inv_std,
            in_proj_w,
            in_proj_b,
            in_norm_w,
            in_norm_b,
            blocks,
            out_norm_w,
            out_norm_b,
            harm_re_w,
            harm_re_b,
            harm_im_w,
            harm_im_b,
            noise_w,
            noise_b,
            gci_w,
            gci_b,
            spec_smooth_re,
            spec_smooth_im,
            spec_smooth_noise,
            inv_sqrt_k,
            gci_env_lut,
        });

        Ok(Self {
            weights,
            block_states,
            x_norm: vec![0.0f32; in_dim],
            h_buf: vec![0.0f32; channels],
            tmp_c: vec![0.0f32; channels],
            mlp_buf: vec![0.0f32; hidden],
            y_re_buf: [0.0; N_BINS],
            y_im_buf: [0.0; N_BINS],
            spec_scratch: [0.0; N_BINS],
            h_re_buf: [0.0; N_BINS],
            h_im_buf: [0.0; N_BINS],
            n_re_buf: [0.0; N_BINS],
            n_im_buf: [0.0; N_BINS],
            ifft_frame: [0.0; N_FFT],
            h_win_buf: [0.0; N_FFT],
            n_win_buf: [0.0; N_FFT],
            phase_rad: 0.0,
            prev_f0_hz: 220.0,
            prev_vuv: 0.0,
            prev_gci_mod: 0.5,
            jitter_lp: 0.0,
            rng: FastGaussRng::new(0x5631_3547_4f4c_4421),
            fft: Fft1024::new(),
            ola: ColaOla1024::new(),
        })
    }

    pub fn from_mvx1_bytes(bytes: &[u8]) -> Result<Self, Mvx1Error> {
        Self::from_mvx1(&Mvx1File::from_bytes(bytes)?)
    }

    pub fn from_mvx1_path(path: impl AsRef<Path>) -> Result<Self, Mvx1Error> {
        Self::from_mvx1(&Mvx1File::from_path(path)?)
    }

    pub fn config(&self) -> &CausalWavehaxConfig {
        &self.weights.cfg
    }

    pub fn fft_mut(&mut self) -> &mut Fft1024 {
        &mut self.fft
    }

    pub fn reset(&mut self) {
        for st in &mut self.block_states {
            st.ring.fill(0.0);
            st.write_pos = 0;
        }
        self.h_win_buf.fill(0.0);
        self.n_win_buf.fill(0.0);
        self.phase_rad = 0.0;
        self.prev_f0_hz = 220.0;
        self.prev_vuv = 0.0;
        self.prev_gci_mod = 0.5;
        self.jitter_lp = 0.0;
        self.rng = FastGaussRng::new(0x5631_3547_4f4c_4421);
        self.ola.reset();
    }

    pub fn predict_filters(
        &mut self,
        raw_feat: &[f32],
        out_m_re: &mut [f32; N_BINS],
        out_m_im: &mut [f32; N_BINS],
        out_g_noise: &mut [f32; N_BINS],
    ) -> f32 {
        let w = &self.weights;
        let in_dim = w.cfg.in_dim;
        let c_dim = w.cfg.channels;
        debug_assert!(raw_feat.len() >= in_dim);

        for i in 0..in_dim {
            let v = raw_feat.get(i).copied().unwrap_or(0.0);
            let safe_v = if v.is_finite() { v } else { 0.0 };
            self.x_norm[i] = (safe_v - w.feat_mean[i]) * w.feat_inv_std[i];
        }

        w.in_proj_w.matvec_add_bias(&w.in_proj_b, &self.x_norm, &mut self.h_buf);
        layer_norm_inplace(&mut self.h_buf, &w.in_norm_w, &w.in_norm_b, LN_EPS);

        for (blk, st) in w.blocks.iter().zip(self.block_states.iter_mut()) {
            let ring_len = blk.ring_len;
            let wp = st.write_pos;
            let dst_off = wp * c_dim;
            st.ring[dst_off..dst_off + c_dim].copy_from_slice(&self.h_buf);

            self.tmp_c.copy_from_slice(&blk.dw_bias);
            let k_sz = blk.kernel_size;
            let dil = blk.dilation;
            for k in 0..k_sz {
                let lag = (k_sz - 1 - k) * dil;
                let slot = (wp + ring_len - lag) % ring_len;
                let x_slot = &st.ring[slot * c_dim..(slot + 1) * c_dim];
                let w_k = &blk.dw_weight_kc[k * c_dim..(k + 1) * c_dim];
                fma_slice(&mut self.tmp_c, x_slot, w_k);
            }
            st.write_pos = if wp + 1 == ring_len { 0 } else { wp + 1 };

            layer_norm_inplace(&mut self.tmp_c, &blk.norm_w, &blk.norm_b, LN_EPS);
            blk.pw1_w.matvec_add_bias(&blk.pw1_b, &self.tmp_c, &mut self.mlp_buf);
            for v in self.mlp_buf.iter_mut() {
                *v = gelu_tanh_f32(*v);
            }
            blk.pw2_w.matvec_add_bias(&blk.pw2_b, &self.mlp_buf, &mut self.tmp_c);
            fma_slice(&mut self.h_buf, &blk.gamma, &self.tmp_c);
        }

        layer_norm_inplace(&mut self.h_buf, &w.out_norm_w, &w.out_norm_b, LN_EPS);

        w.harm_re_w.matvec_add_bias(&w.harm_re_b, &self.h_buf, out_m_re);
        w.harm_im_w.matvec_add_bias(&w.harm_im_b, &self.h_buf, out_m_im);
        w.noise_w.matvec_add_bias(&w.noise_b, &self.h_buf, out_g_noise);

        if let Some(ref sm) = w.spec_smooth_re {
            sm.apply_residual(out_m_re, &mut self.spec_scratch);
        }
        if let Some(ref sm) = w.spec_smooth_im {
            sm.apply_residual(out_m_im, &mut self.spec_scratch);
        }
        if let Some(ref sm) = w.spec_smooth_noise {
            sm.apply_residual(out_g_noise, &mut self.spec_scratch);
        }

        for g in out_g_noise.iter_mut() {
            *g = NOISE_SCALE * softplus_f32(*g);
        }

        if let Some(ref gw) = w.gci_w {
            let mut dot = w.gci_b;
            for c in 0..c_dim {
                dot += gw[c] * self.h_buf[c];
            }
            sigmoid_f32(dot)
        } else if in_dim > 54 {
            let v = raw_feat.get(54).copied().unwrap_or(0.5);
            if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.5 }
        } else {
            0.5
        }
    }

    pub fn process_frame_with_priors(
        &mut self,
        raw_feat: &[f32],
        h_re: &[f32; N_BINS],
        h_im: &[f32; N_BINS],
        n_re: &[f32; N_BINS],
        n_im: &[f32; N_BINS],
        out_240: &mut [f32; HOP],
    ) {
        let mut m_re = [0.0f32; N_BINS];
        let mut m_im = [0.0f32; N_BINS];
        let mut g_noise = [0.0f32; N_BINS];
        let gci_mod = self.predict_filters(raw_feat, &mut m_re, &mut m_im, &mut g_noise);
        self.prev_gci_mod = gci_mod;

        for k in 0..N_BINS {
            let hr = h_re[k];
            let hi = h_im[k];
            let mr = m_re[k];
            let mi = m_im[k];
            let gn = g_noise[k];
            self.y_re_buf[k] = hr * mr - hi * mi + n_re[k] * gn;
            self.y_im_buf[k] = hr * mi + hi * mr + n_im[k] * gn;
        }
        self.y_im_buf[0] = 0.0;
        self.y_im_buf[N_BINS - 1] = 0.0;

        self.fft.irfft_1024(&self.y_re_buf, &self.y_im_buf, &mut self.ifft_frame);
        let win = *self.fft.hann_window();
        let inv_denom = *self.fft.ola_inv_denom_240();
        self.ola.push_frame(&self.ifft_frame, &win, &inv_denom, out_240);
    }

    #[inline]
    fn synthesize_streaming_priors(&mut self, f0_target: f64, vuv_target: f32, gci_strength: f32) {
        let w = &self.weights;
        self.h_win_buf.copy_within(HOP..N_FFT, 0);
        self.n_win_buf.copy_within(HOP..N_FFT, 0);

        let sr = w.cfg.sr as f64;
        let inv_sr = 1.0 / sr;
        let nyq_hi = 0.48 * sr as f32;
        let nyq_lo = 0.45 * sr as f32;
        let inv_nyq_span = 1.0 / (nyq_hi - nyq_lo);

        let f0_start = self.prev_f0_hz;
        let f0_end = if vuv_target > 0.5 { f0_target.clamp(F0_MIN_HZ, F0_MAX_HZ) } else { f0_start };
        let vuv_start = self.prev_vuv;
        let vuv_end = vuv_target.clamp(0.0, 1.0);
        let g_start = self.prev_gci_mod.clamp(0.0, 1.0);
        let g_end = gci_strength.clamp(0.0, 1.0);

        let base = N_FFT - HOP;
        let inv_hop = 1.0 / (HOP as f64);
        let inv_tau = 1.0 / TAU;
        let lut_len_f = GCI_LUT_LEN as f64;
        let lut_mask = GCI_LUT_LEN - 1;

        for s in 0..HOP {
            let alpha = (s as f64 + 1.0) * inv_hop;
            let f0_n = f0_start + (f0_end - f0_start) * alpha;
            let vuv_n = vuv_start + (vuv_end - vuv_start) * (alpha as f32);
            let g_n = g_start + (g_end - g_start) * (alpha as f32);

            let g_jit = self.rng.next_gauss() as f64;
            self.jitter_lp = 0.992 * self.jitter_lp + 0.008 * g_jit;
            let f0_jit = if vuv_n > 0.05 {
                (f0_n * (1.0 + 0.0026 * self.jitter_lp)).clamp(F0_MIN_HZ, F0_MAX_HZ)
            } else {
                f0_n
            };

            self.phase_rad += TAU * f0_jit * inv_sr;
            if self.phase_rad >= TAU {
                self.phase_rad -= TAU * (self.phase_rad / TAU).floor();
            }

            let h_sample = if vuv_n > 1e-5 {
                let k_max = ((0.48 * sr / f0_jit) as usize).min(MAX_HARMONICS);
                let k_flat = ((0.45 * sr / f0_jit) as usize).min(k_max);
                let s1 = self.phase_rad.sin() as f32;
                let c1 = self.phase_rad.cos() as f32;
                let s2 = 2.0 * s1 * c1;
                let c2 = c1 * c1 - s1 * s1;
                let s3 = s2 * c1 + c2 * s1;
                let c3 = c2 * c1 - s2 * s1;
                let s4 = 2.0 * s2 * c2;
                let c4 = c2 * c2 - s2 * s2;

                let (mut sk0, mut ck0) = (s1, c1);
                let (mut sk1, mut ck1) = (s2, c2);
                let (mut sk2, mut ck2) = (s3, c3);
                let (mut sk3, mut ck3) = (s4, c4);
                let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

                let mut k = 1usize;
                while k + 3 <= k_flat {
                    a0 += sk0 * w.inv_sqrt_k[k];
                    a1 += sk1 * w.inv_sqrt_k[k + 1];
                    a2 += sk2 * w.inv_sqrt_k[k + 2];
                    a3 += sk3 * w.inv_sqrt_k[k + 3];

                    let ns0 = sk0 * c4 + ck0 * s4;
                    let nc0 = ck0 * c4 - sk0 * s4;
                    let ns1 = sk1 * c4 + ck1 * s4;
                    let nc1 = ck1 * c4 - sk1 * s4;
                    let ns2 = sk2 * c4 + ck2 * s4;
                    let nc2 = ck2 * c4 - sk2 * s4;
                    let ns3 = sk3 * c4 + ck3 * s4;
                    let nc3 = ck3 * c4 - sk3 * s4;
                    sk0 = ns0;
                    ck0 = nc0;
                    sk1 = ns1;
                    ck1 = nc1;
                    sk2 = ns2;
                    ck2 = nc2;
                    sk3 = ns3;
                    ck3 = nc3;
                    k += 4;
                }

                let mut acc = (a0 + a1) + (a2 + a3);
                let mut sk = sk0;
                let mut ck = ck0;
                let f0_f32 = f0_jit as f32;
                while k <= k_max {
                    let fk = f0_f32 * (k as f32);
                    let taper = ((nyq_hi - fk) * inv_nyq_span).clamp(0.0, 1.0);
                    acc += sk * w.inv_sqrt_k[k] * taper;
                    let next_s = sk * c1 + ck * s1;
                    let next_c = ck * c1 - sk * s1;
                    sk = next_s;
                    ck = next_c;
                    k += 1;
                }
                0.25 * vuv_n * acc
            } else {
                0.0
            };
            self.h_win_buf[base + s] = h_sample;

            let raw_white = self.rng.next_gauss();
            let white = GCI_NOISE_SOFT_CLIP_SIGMA * (raw_white / GCI_NOISE_SOFT_CLIP_SIGMA).tanh();
            let gci_eff = g_n * vuv_n;
            let env = if gci_eff > 1e-5 {
                let mut u = self.phase_rad * inv_tau - GCI_PHI_SHIFT;
                if u < 0.0 {
                    u += 1.0;
                } else if u >= 1.0 {
                    u -= 1.0;
                }
                let pos = u * lut_len_f;
                let idx0 = (pos as usize) & lut_mask;
                let idx1 = (idx0 + 1) & lut_mask;
                let frac = (pos - (idx0 as f64)) as f32;
                let e_gci = w.gci_env_lut[idx0] + (w.gci_env_lut[idx1] - w.gci_env_lut[idx0]) * frac;
                (1.0 - gci_eff) + gci_eff * e_gci
            } else {
                1.0
            };
            self.n_win_buf[base + s] = white * env;
        }

        self.prev_f0_hz = f0_end;
        self.prev_vuv = vuv_end;
        self.prev_gci_mod = g_end;

        self.fft.windowed_rfft_1024(&self.h_win_buf, &mut self.h_re_buf, &mut self.h_im_buf);
        self.fft.windowed_rfft_1024(&self.n_win_buf, &mut self.n_re_buf, &mut self.n_im_buf);
    }

    pub fn process_frame(&mut self, raw_feat: &[f32], out_240: &mut [f32; HOP]) {
        let mut m_re = [0.0f32; N_BINS];
        let mut m_im = [0.0f32; N_BINS];
        let mut g_noise = [0.0f32; N_BINS];
        let gci_mod = self.predict_filters(raw_feat, &mut m_re, &mut m_im, &mut g_noise);

        let lf = raw_feat.get(48).copied().unwrap_or(0.0);
        let log_f0_norm = if lf.is_finite() { lf } else { 0.0 };
        let vv = raw_feat.get(49).copied().unwrap_or(0.0);
        let vuv = if vv.is_finite() { vv.clamp(0.0, 1.0) } else { 0.0 };
        let f0_hz = 220.0 * 2.0f64.powf(log_f0_norm as f64);

        self.synthesize_streaming_priors(f0_hz, vuv, gci_mod);

        for k in 0..N_BINS {
            let hr = self.h_re_buf[k];
            let hi = self.h_im_buf[k];
            let mr = m_re[k];
            let mi = m_im[k];
            let gn = g_noise[k];
            self.y_re_buf[k] = hr * mr - hi * mi + self.n_re_buf[k] * gn;
            self.y_im_buf[k] = hr * mi + hi * mr + self.n_im_buf[k] * gn;
        }
        self.y_im_buf[0] = 0.0;
        self.y_im_buf[N_BINS - 1] = 0.0;

        self.fft.irfft_1024(&self.y_re_buf, &self.y_im_buf, &mut self.ifft_frame);
        let win = *self.fft.hann_window();
        let inv_denom = *self.fft.ola_inv_denom_240();
        self.ola.push_frame(&self.ifft_frame, &win, &inv_denom, out_240);
    }

    pub fn flush_ola(&mut self, out_240: &mut [f32; HOP]) {
        let inv_denom = *self.fft.ola_inv_denom_240();
        self.ola.flush_zeros(&inv_denom, out_240);
    }

    pub fn synthetic_v15_mvx1(seed: u32) -> Result<Vec<u8>, Mvx1Error> {
        let in_dim = IN_DIM;
        let c = 192usize;
        let k = 5usize;
        let dilations = [1usize, 2, 4, 8, 1, 2, 4, 8];
        let mlp_mult = 2usize;
        let h = c * mlp_mult;

        let mut rng = FastGaussRng::new((seed as u64) ^ 0x1515_cafe_babe_0001);
        let mut fill_scaled = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| rng.next_gauss() * scale).collect()
        };

        let mut w = Mvx1Writer::new("causal_wavehax_v15");
        w.set_meta_usize("in_dim", in_dim);
        w.set_meta_usize("channels", c);
        w.set_meta_usize("kernel_size", k);
        w.set_meta_usize_vec("dilations", &dilations);
        w.set_meta_usize("mlp_mult", mlp_mult);
        w.set_meta_usize("spec_conv_kernel", 0);

        w.add_f32("feat_mean", &[in_dim], &vec![0.0; in_dim])?;
        w.add_f32("feat_std", &[in_dim], &vec![1.0; in_dim])?;
        w.add_f16("in_proj.weight", &[c, in_dim], &fill_scaled(c * in_dim, 0.08))?;
        w.add_f16("in_proj.bias", &[c], &vec![0.0; c])?;
        w.add_f16("in_norm.weight", &[c], &vec![1.0; c])?;
        w.add_f16("in_norm.bias", &[c], &vec![0.0; c])?;

        for i in 0..dilations.len() {
            w.add_f16(&format!("blocks.{i}.dwconv.weight"), &[c, k], &fill_scaled(c * k, 0.15))?;
            w.add_f16(&format!("blocks.{i}.dwconv.bias"), &[c], &vec![0.0; c])?;
            w.add_f16(&format!("blocks.{i}.norm.weight"), &[c], &vec![1.0; c])?;
            w.add_f16(&format!("blocks.{i}.norm.bias"), &[c], &vec![0.0; c])?;
            w.add_f16(&format!("blocks.{i}.pw1.weight"), &[h, c], &fill_scaled(h * c, 0.06))?;
            w.add_f16(&format!("blocks.{i}.pw1.bias"), &[h], &vec![0.0; h])?;
            w.add_f16(&format!("blocks.{i}.pw2.weight"), &[c, h], &fill_scaled(c * h, 0.05))?;
            w.add_f16(&format!("blocks.{i}.pw2.bias"), &[c], &vec![0.0; c])?;
            w.add_f16(&format!("blocks.{i}.gamma"), &[c], &vec![0.1; c])?;
        }

        w.add_f16("out_norm.weight", &[c], &vec![1.0; c])?;
        w.add_f16("out_norm.bias", &[c], &vec![0.0; c])?;
        w.add_f16("harm_re_head.weight", &[N_BINS, c], &fill_scaled(N_BINS * c, 0.03))?;
        w.add_f16("harm_re_head.bias", &[N_BINS], &vec![0.25; N_BINS])?;
        w.add_f16("harm_im_head.weight", &[N_BINS, c], &fill_scaled(N_BINS * c, 0.03))?;
        w.add_f16("harm_im_head.bias", &[N_BINS], &vec![0.0; N_BINS])?;
        w.add_f16("noise_head.weight", &[N_BINS, c], &fill_scaled(N_BINS * c, 0.03))?;
        w.add_f16("noise_head.bias", &[N_BINS], &vec![-3.0; N_BINS])?;
        w.add_f16("gci_head.weight", &[1, c], &fill_scaled(c, 0.05))?;
        w.add_f16("gci_head.bias", &[1], &[0.5])?;

        w.finish()
    }
}

// ---------------------------------------------------------------------------
// LiveVoiceMapperV15 & LiveMidiVoiceV15 (Arc-shared weights)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LiveMapperConfig {
    pub num_singers: usize,
    pub ctrl_dim: usize,
    pub embed_dim: usize,
    pub hidden: usize,
    pub out_dim: usize,
}

struct LiveMapperWeights {
    cfg: LiveMapperConfig,
    singer_embed: Vec<f32>,
    fc1_w: DenseMatrix,
    fc1_b: Vec<f32>,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    fc2_w: DenseMatrix,
    fc2_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc3_w: DenseMatrix,
    fc3_b: Vec<f32>,
}

/// Zero-allocation live control-to-acoustic feature mapper (`~100 KiB` FP16).
#[derive(Clone)]
pub struct LiveVoiceMapperV15 {
    weights: Arc<LiveMapperWeights>,
    in_buf: Vec<f32>,
    h1_buf: Vec<f32>,
    h2_buf: Vec<f32>,
    out_53: Vec<f32>,
}

impl LiveVoiceMapperV15 {
    pub fn from_mvx1(file: &Mvx1File) -> Result<Self, Mvx1Error> {
        let hdr = file.header();
        if hdr.kind != "live_mapper_v15" {
            return Err(Mvx1Error::InvalidModelKind {
                expected: "live_mapper_v15".to_string(),
                actual: hdr.kind.clone(),
            });
        }

        let num_singers = file.header_usize("num_singers", 8)?;
        let ctrl_dim = file.header_usize("ctrl_dim", 8)?;
        let embed_dim = file.header_usize("embed_dim", 16)?;
        let hidden = file.header_usize("hidden", 160)?;
        let out_dim = file.header_usize("out_dim", 53)?;

        if num_singers == 0 || ctrl_dim != 8 || embed_dim == 0 || hidden == 0 || out_dim != 53 {
            return Err(Mvx1Error::InvalidConfig(format!(
                "unexpected live_mapper_v15 dims: singers={num_singers}, ctrl={ctrl_dim}, embed={embed_dim}, hidden={hidden}, out={out_dim}"
            )));
        }

        let in_total = ctrl_dim
            .checked_add(embed_dim)
            .ok_or_else(|| Mvx1Error::InvalidConfig("ctrl_dim + embed_dim overflow".to_string()))?;

        let weights = Arc::new(LiveMapperWeights {
            cfg: LiveMapperConfig { num_singers, ctrl_dim, embed_dim, hidden, out_dim },
            singer_embed: file.tensor_f32_with_shape("singer_embed", &[num_singers, embed_dim])?,
            fc1_w: DenseMatrix::load(file, "fc1.weight", hidden, in_total)?,
            fc1_b: file.tensor_f32_with_shape("fc1.bias", &[hidden])?,
            ln1_w: file.tensor_f32_with_shape("ln1.weight", &[hidden])?,
            ln1_b: file.tensor_f32_with_shape("ln1.bias", &[hidden])?,
            fc2_w: DenseMatrix::load(file, "fc2.weight", hidden, hidden)?,
            fc2_b: file.tensor_f32_with_shape("fc2.bias", &[hidden])?,
            ln2_w: file.tensor_f32_with_shape("ln2.weight", &[hidden])?,
            ln2_b: file.tensor_f32_with_shape("ln2.bias", &[hidden])?,
            fc3_w: DenseMatrix::load(file, "fc3.weight", out_dim, hidden)?,
            fc3_b: file.tensor_f32_with_shape("fc3.bias", &[out_dim])?,
        });

        Ok(Self {
            weights,
            in_buf: vec![0.0f32; in_total],
            h1_buf: vec![0.0f32; hidden],
            h2_buf: vec![0.0f32; hidden],
            out_53: vec![0.0f32; out_dim],
        })
    }

    pub fn from_mvx1_bytes(bytes: &[u8]) -> Result<Self, Mvx1Error> {
        Self::from_mvx1(&Mvx1File::from_bytes(bytes)?)
    }

    pub fn from_mvx1_path(path: impl AsRef<Path>) -> Result<Self, Mvx1Error> {
        Self::from_mvx1(&Mvx1File::from_path(path)?)
    }

    pub fn config(&self) -> &LiveMapperConfig {
        &self.weights.cfg
    }

    pub fn predict_out53(&mut self, singer_id: usize, ctrl: &[f32; 8], out_53: &mut [f32; 53]) {
        let w = &self.weights;
        let sid = singer_id.min(w.cfg.num_singers - 1);
        let embed_dim = w.cfg.embed_dim;

        for i in 0..8 {
            let v = ctrl[i];
            self.in_buf[i] = if v.is_finite() { v } else { 0.0 };
        }
        let emb_off = sid * embed_dim;
        self.in_buf[8..8 + embed_dim].copy_from_slice(&w.singer_embed[emb_off..emb_off + embed_dim]);

        w.fc1_w.matvec_add_bias(&w.fc1_b, &self.in_buf, &mut self.h1_buf);
        layer_norm_inplace(&mut self.h1_buf, &w.ln1_w, &w.ln1_b, LN_EPS);
        for v in self.h1_buf.iter_mut() {
            *v = gelu_tanh_f32(*v);
        }

        w.fc2_w.matvec_add_bias(&w.fc2_b, &self.h1_buf, &mut self.h2_buf);
        layer_norm_inplace(&mut self.h2_buf, &w.ln2_w, &w.ln2_b, LN_EPS);
        for v in self.h2_buf.iter_mut() {
            *v = gelu_tanh_f32(*v);
        }

        w.fc3_w.matvec_add_bias(&w.fc3_b, &self.h2_buf, &mut self.out_53);
        out_53.copy_from_slice(&self.out_53[0..53]);
    }

    pub fn predict_frame(&mut self, singer_id: usize, ctrl: &[f32; 8], out_55: &mut [f32; 55]) {
        let mut raw_53 = [0.0f32; 53];
        self.predict_out53(singer_id, ctrl, &mut raw_53);

        out_55[0..48].copy_from_slice(&raw_53[0..48]);
        out_55[48] = self.in_buf[0];
        out_55[49] = self.in_buf[1].clamp(0.0, 1.0);
        out_55[50..54].copy_from_slice(&raw_53[48..52]);
        out_55[54] = raw_53[52];
    }

    pub fn synthetic_v15_mvx1(seed: u32) -> Result<Vec<u8>, Mvx1Error> {
        let num_singers = 8usize;
        let ctrl_dim = 8usize;
        let embed_dim = 16usize;
        let hidden = 160usize;
        let out_dim = 53usize;
        let in_total = ctrl_dim + embed_dim;

        let mut s = (seed as u64) ^ 0xdead_beef_cafe_1515;
        let mut next_f32 = |scale: f32| -> f32 {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let u = (((z ^ (z >> 31)) >> 40) as f32) * (1.0 / 16_777_216.0);
            (u * 2.0 - 1.0) * scale
        };
        let mut fill = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| next_f32(scale)).collect() };

        let mut w = Mvx1Writer::new("live_mapper_v15");
        w.set_meta_usize("num_singers", num_singers);
        w.set_meta_usize("ctrl_dim", ctrl_dim);
        w.set_meta_usize("embed_dim", embed_dim);
        w.set_meta_usize("hidden", hidden);
        w.set_meta_usize("out_dim", out_dim);

        w.add_f16("singer_embed", &[num_singers, embed_dim], &fill(num_singers * embed_dim, 0.5))?;
        w.add_f16("fc1.weight", &[hidden, in_total], &fill(hidden * in_total, 0.15))?;
        w.add_f16("fc1.bias", &[hidden], &vec![0.0; hidden])?;
        w.add_f16("ln1.weight", &[hidden], &vec![1.0; hidden])?;
        w.add_f16("ln1.bias", &[hidden], &vec![0.0; hidden])?;
        w.add_f16("fc2.weight", &[hidden, hidden], &fill(hidden * hidden, 0.08))?;
        w.add_f16("fc2.bias", &[hidden], &vec![0.0; hidden])?;
        w.add_f16("ln2.weight", &[hidden], &vec![1.0; hidden])?;
        w.add_f16("ln2.bias", &[hidden], &vec![0.0; hidden])?;
        w.add_f16("fc3.weight", &[out_dim, hidden], &fill(out_dim * hidden, 0.08))?;
        let mut fc3_b = vec![-2.5f32; out_dim];
        fc3_b[48] = 0.15;
        fc3_b[49] = 0.25;
        fc3_b[50] = 0.45;
        fc3_b[51] = 0.65;
        fc3_b[52] = 0.70;
        w.add_f16("fc3.bias", &[out_dim], &fc3_b)?;
        w.finish()
    }
}

/// Complete real-time MIDI-playable vocal voice combining [`LiveVoiceMapperV15`] +
/// [`CausalWavehaxV15`] with smooth portamento, onset-delayed vibrato, and clickless envelope.
#[derive(Clone)]
pub struct LiveMidiVoiceV15 {
    mapper: LiveVoiceMapperV15,
    vocoder: CausalWavehaxV15,

    singer_id: usize,
    active_midi: Option<u8>,
    gate: bool,
    target_f0_hz: f64,
    smooth_f0_hz: f64,
    velocity: f32,

    target_effort: f32,
    smooth_effort: f32,
    target_breath: f32,
    smooth_breath: f32,
    target_tension: f32,
    smooth_tension: f32,
    target_vx: f32,
    smooth_vx: f32,
    target_vy: f32,
    smooth_vy: f32,

    vib_depth_cents: f32,
    vib_rate_hz: f32,
    pitch_bend_semitones: f32,

    note_age_sec: f32,
    vib_phase: f64,
    env_gain: f32,
    prev_env_gain: f32,

    feat_55: [f32; 55],
    frame_buf: [f32; HOP],
    frame_pos: usize,
}

impl LiveMidiVoiceV15 {
    pub fn new(mapper: LiveVoiceMapperV15, vocoder: CausalWavehaxV15) -> Self {
        Self {
            mapper,
            vocoder,
            singer_id: 0,
            active_midi: None,
            gate: false,
            target_f0_hz: 261.6256,
            smooth_f0_hz: 261.6256,
            velocity: 0.8,
            target_effort: 0.80,
            smooth_effort: 0.80,
            target_breath: 0.12,
            smooth_breath: 0.12,
            target_tension: 0.10,
            smooth_tension: 0.10,
            target_vx: 0.05,
            smooth_vx: 0.05,
            target_vy: 0.65,
            smooth_vy: 0.65,
            vib_depth_cents: 26.0,
            vib_rate_hz: 5.5,
            pitch_bend_semitones: 0.0,
            note_age_sec: 0.0,
            vib_phase: 0.0,
            env_gain: 0.0,
            prev_env_gain: 0.0,
            feat_55: [0.0; 55],
            frame_buf: [0.0; HOP],
            frame_pos: HOP,
        }
    }

    #[inline]
    pub fn set_singer(&mut self, id: usize) {
        self.singer_id = id.min(self.mapper.config().num_singers.saturating_sub(1));
    }

    #[inline]
    pub fn set_vowel(&mut self, vx: f32, vy: f32) {
        if vx.is_finite() {
            self.target_vx = vx.clamp(-1.5, 1.5);
        }
        if vy.is_finite() {
            self.target_vy = vy.clamp(-1.5, 1.5);
        }
    }

    #[inline]
    pub fn set_expression(&mut self, effort: f32, breath: f32, tension: f32) {
        if effort.is_finite() {
            self.target_effort = effort.clamp(0.0, 1.2);
        }
        if breath.is_finite() {
            self.target_breath = breath.clamp(0.0, 1.0);
        }
        if tension.is_finite() {
            self.target_tension = tension.clamp(-1.5, 1.5);
        }
    }

    #[inline]
    pub fn set_vibrato(&mut self, depth_cents: f32, rate_hz: f32) {
        if depth_cents.is_finite() {
            self.vib_depth_cents = depth_cents.clamp(0.0, 120.0);
        }
        if rate_hz.is_finite() {
            self.vib_rate_hz = rate_hz.clamp(1.0, 12.0);
        }
    }

    #[inline]
    pub fn set_pitch_bend_semitones(&mut self, semitones: f32) {
        if semitones.is_finite() {
            self.pitch_bend_semitones = semitones.clamp(-24.0, 24.0);
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.gate || self.env_gain > 1e-4 || self.prev_env_gain > 1e-4
    }

    #[inline]
    pub fn is_gated(&self) -> bool {
        self.gate
    }

    #[inline]
    pub fn active_midi(&self) -> Option<u8> {
        self.active_midi
    }

    #[inline]
    pub fn env_gain(&self) -> f32 {
        self.env_gain
    }

    #[inline]
    pub fn note_on(&mut self, midi: u8, vel: f32) {
        let hz = 440.0 * 2.0f64.powf((midi as f64 - 69.0) / 12.0);
        if !self.gate {
            if self.env_gain <= 1e-4 {
                self.vocoder.reset();
                self.smooth_effort = self.target_effort * vel.clamp(0.05, 1.0);
                self.smooth_breath = self.target_breath;
                self.smooth_tension = self.target_tension;
                self.smooth_vx = self.target_vx;
                self.smooth_vy = self.target_vy;
            }
            self.smooth_f0_hz = hz;
            self.note_age_sec = 0.0;
            self.vib_phase = 0.0;
        } else {
            self.note_age_sec = self.note_age_sec.min(0.12);
        }
        self.active_midi = Some(midi);
        self.target_f0_hz = hz;
        self.velocity = vel.clamp(0.05, 1.0);
        self.gate = true;
    }

    #[inline]
    pub fn note_off(&mut self, midi: u8) {
        if self.active_midi == Some(midi) {
            self.gate = false;
            self.active_midi = None;
        }
    }

    #[inline]
    pub fn force_release(&mut self) {
        self.gate = false;
        self.active_midi = None;
    }

    pub fn reset(&mut self) {
        self.vocoder.reset();
        self.gate = false;
        self.active_midi = None;
        self.note_age_sec = 0.0;
        self.vib_phase = 0.0;
        self.env_gain = 0.0;
        self.prev_env_gain = 0.0;
        self.pitch_bend_semitones = 0.0;
        self.frame_buf.fill(0.0);
        self.frame_pos = HOP;
    }

    #[inline]
    fn render_next_frame(&mut self) {
        const FRAME_DT: f32 = (HOP as f32) / 48_000.0;

        if !self.gate && self.env_gain <= 1e-4 && self.prev_env_gain <= 1e-4 {
            self.env_gain = 0.0;
            self.prev_env_gain = 0.0;
            self.frame_buf.fill(0.0);
            self.frame_pos = 0;
            return;
        }

        let a_pitch = 1.0 - (-(FRAME_DT as f64) / 0.024).exp();
        let a_ctrl = 1.0 - (-FRAME_DT / 0.022).exp();

        self.smooth_f0_hz += (self.target_f0_hz - self.smooth_f0_hz) * a_pitch;
        self.smooth_effort += (self.target_effort * self.velocity - self.smooth_effort) * a_ctrl;
        self.smooth_breath += (self.target_breath - self.smooth_breath) * a_ctrl;
        self.smooth_tension += (self.target_tension - self.smooth_tension) * a_ctrl;
        self.smooth_vx += (self.target_vx - self.smooth_vx) * a_ctrl;
        self.smooth_vy += (self.target_vy - self.smooth_vy) * a_ctrl;

        if self.gate {
            self.note_age_sec += FRAME_DT;
        }
        self.vib_phase += TAU * (self.vib_rate_hz as f64) * (FRAME_DT as f64);
        if self.vib_phase >= TAU {
            self.vib_phase -= TAU;
        }
        let vib_depth = ((self.note_age_sec - 0.14) / 0.28).clamp(0.0, 1.0);
        let vib_semitones =
            ((self.vib_depth_cents as f64) / 100.0) * (vib_depth as f64) * self.vib_phase.sin();
        let bend_semi = self.pitch_bend_semitones as f64;
        let f0_inst = self.smooth_f0_hz * 2.0f64.powf((vib_semitones + bend_semi) / 12.0);

        self.prev_env_gain = self.env_gain;
        let target_env = if self.gate { self.velocity } else { 0.0 };
        let env_tau = if self.gate { 0.025 } else { 0.075 };
        let a_env = 1.0 - (-FRAME_DT / env_tau).exp();
        self.env_gain += (target_env - self.env_gain) * a_env;
        if !self.gate && self.env_gain < 1e-4 {
            self.env_gain = 0.0;
        }

        let vuv = if self.gate || self.env_gain > 0.01 { 1.0 } else { 0.0 };
        let log_f0_norm = if vuv > 0.5 { f0_inst.max(65.0).log2() as f32 - 220.0f64.log2() as f32 } else { 0.0 };
        let log_f0_mapper = if vuv > 0.5 { log_f0_norm.clamp(-0.65, 1.15) } else { 0.0 };
        let note_age_norm = (self.note_age_sec / 1.5).clamp(0.0, 1.0);

        let ctrl = [
            log_f0_mapper,
            vuv,
            self.smooth_effort.clamp(0.08, 1.15),
            self.smooth_breath.clamp(0.05, 0.70),
            self.smooth_tension.clamp(-1.2, 1.2),
            self.smooth_vx,
            self.smooth_vy,
            note_age_norm,
        ];

        self.mapper.predict_frame(self.singer_id, &ctrl, &mut self.feat_55);
        self.feat_55[48] = log_f0_norm;
        self.feat_55[49] = vuv;
        for a in &mut self.feat_55[50..54] {
            *a = a.clamp(0.0, 1.0);
        }
        self.feat_55[54] = if vuv > 0.5 { self.feat_55[54].clamp(0.15, 0.95) } else { 0.0 };

        self.vocoder.process_frame(&self.feat_55, &mut self.frame_buf);

        let g0 = self.prev_env_gain;
        let dg = (self.env_gain - g0) / (HOP as f32);
        for i in 0..HOP {
            let s = self.frame_buf[i] * (g0 + dg * (i as f32));
            self.frame_buf[i] = if s.is_finite() && s.abs() >= 1e-30 { s } else { 0.0 };
        }
        self.frame_pos = 0;
    }

    pub fn process_block(&mut self, out: &mut [f32]) {
        let mut written = 0usize;
        let total = out.len();
        while written < total {
            if self.frame_pos >= HOP {
                self.render_next_frame();
            }
            let avail = HOP - self.frame_pos;
            let take = avail.min(total - written);
            out[written..written + take]
                .copy_from_slice(&self.frame_buf[self.frame_pos..self.frame_pos + take]);
            self.frame_pos += take;
            written += take;
        }
    }
}

// ---------------------------------------------------------------------------
// High-level Ursula CLI / bench helpers
// ---------------------------------------------------------------------------

/// Load a paired `(CausalWavehaxV15, LiveVoiceMapperV15)` from `MVX1` files on disk.
pub fn load_default_v15_paths(
    wavehax_path: &Path,
    mapper_path: &Path,
) -> Result<(CausalWavehaxV15, LiveVoiceMapperV15), String> {
    let vocoder = CausalWavehaxV15::from_mvx1_path(wavehax_path).map_err(|e| e.to_string())?;
    let mapper = LiveVoiceMapperV15::from_mvx1_path(mapper_path).map_err(|e| e.to_string())?;
    Ok((vocoder, mapper))
}

/// Render a live multi-frame NPC vocal sequence using `LiveVoiceMapperV15` + `CausalWavehaxV15`.
///
/// Each element of `ctrl_frames` is `[log_f0_norm, vuv, effort, breathiness, tension, vowel_x,
/// vowel_y, note_age_norm]`. Returns `ctrl_frames.len() * HOP` mono `48 kHz` samples.
pub fn render_live_npc_sequence(
    vocoder: &mut CausalWavehaxV15,
    mapper: &mut LiveVoiceMapperV15,
    singer_id: usize,
    ctrl_frames: &[[f32; 8]],
) -> Result<Vec<f32>, String> {
    if singer_id >= mapper.config().num_singers {
        return Err(format!(
            "singer_id {singer_id} out of range (num_singers={})",
            mapper.config().num_singers
        ));
    }
    let total_samples = ctrl_frames
        .len()
        .checked_mul(HOP)
        .ok_or_else(|| "sequence length overflows usize".to_string())?;
    let mut out = vec![0.0f32; total_samples];
    let mut feat_55 = [0.0f32; IN_DIM];
    let mut frame_buf = [0.0f32; HOP];

    for (t, ctrl) in ctrl_frames.iter().enumerate() {
        mapper.predict_frame(singer_id, ctrl, &mut feat_55);
        for a in &mut feat_55[50..54] {
            *a = if a.is_finite() { a.clamp(0.0, 1.0) } else { 0.0 };
        }
        let vuv = feat_55[49];
        feat_55[54] = if vuv > 0.5 && feat_55[54].is_finite() {
            feat_55[54].clamp(0.15, 0.95)
        } else {
            0.0
        };
        vocoder.process_frame(&feat_55, &mut frame_buf);
        let off = t * HOP;
        out[off..off + HOP].copy_from_slice(&frame_buf);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests (unit + real MLX parity + causality + 16-NPC single-core bench)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    const REAL_WAVEHAX_PATH: &str = "models/causal_wavehax_v15_gold.mvx1";
    const REAL_MAPPER_PATH: &str = "models/live_mapper_v15.mvx1";
    const REAL_FIXTURE_PATH: &str = "models/v15_parity_fixture.json";

    fn snr_db(reference: &[f32], actual: &[f32]) -> f64 {
        assert_eq!(reference.len(), actual.len());
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&r, &a) in reference.iter().zip(actual.iter()) {
            let rf = r as f64;
            let d = rf - (a as f64);
            sig += rf * rf;
            err += d * d;
        }
        if err <= 1e-30 {
            return 200.0;
        }
        10.0 * (sig.max(1e-30) / err).log10()
    }

    fn json_f32_vec(v: &JsonValue) -> Vec<f32> {
        v.as_array()
            .expect("expected JSON array")
            .iter()
            .map(|x| x.as_f64().expect("expected number") as f32)
            .collect()
    }

    fn centered_stft_frames(fft: &mut Fft1024, wav: &[f32], n_frames: usize) -> (Vec<[f32; N_BINS]>, Vec<[f32; N_BINS]>) {
        let pad = N_FFT / 2;
        let mut padded = vec![0.0f32; wav.len() + 2 * pad];
        padded[pad..pad + wav.len()].copy_from_slice(wav);
        let mut re_all = Vec::with_capacity(n_frames);
        let mut im_all = Vec::with_capacity(n_frames);
        let mut frame = [0.0f32; N_FFT];
        let mut re = [0.0f32; N_BINS];
        let mut im = [0.0f32; N_BINS];
        for m in 0..n_frames {
            let start = m * HOP;
            frame.copy_from_slice(&padded[start..start + N_FFT]);
            fft.windowed_rfft_1024(&frame, &mut re, &mut im);
            re_all.push(re);
            im_all.push(im);
        }
        (re_all, im_all)
    }

    #[test]
    fn mvx1_f16_roundtrip_and_malformed_input_errors() {
        for bits in 0u32..=0xffff {
            let h = bits as u16;
            let f = f16_to_f32(h);
            let h2 = f32_to_f16(f);
            let exp = (h >> 10) & 0x1f;
            let mant = h & 0x03ff;
            if exp == 31 && mant != 0 {
                assert!(f.is_nan());
                assert_eq!((h2 >> 10) & 0x1f, 31);
                assert_ne!(h2 & 0x03ff, 0);
            } else {
                assert_eq!(h, h2, "f16 roundtrip mismatch for {h:#06x}");
            }
        }

        let mut w = Mvx1Writer::new("causal_wavehax_v15");
        w.set_meta_usize("channels", 192);
        w.set_meta_usize_vec("dilations", &[1, 2, 4, 8]);
        let f16_vals = vec![0.0, -0.5, 0.125, 1.5, -3.25, 42.0];
        let f32_vals = vec![1.2345678, -9.876543, 1e-5];
        w.add_f16("t_f16", &[2, 3], &f16_vals).unwrap();
        w.add_f32("t_f32", &[3], &f32_vals).unwrap();
        let bytes = w.finish().unwrap();

        let parsed = Mvx1File::from_bytes(&bytes).unwrap();
        assert_eq!(parsed.header().kind, "causal_wavehax_v15");
        assert_eq!(parsed.header_usize("channels", 0).unwrap(), 192);
        assert_eq!(parsed.header_usize_vec("dilations", &[]).unwrap(), vec![1, 2, 4, 8]);
        assert_eq!(parsed.tensor_f32_with_shape("t_f16", &[2, 3]).unwrap(), f16_vals);
        assert_eq!(parsed.tensor_f32_with_shape("t_f32", &[3]).unwrap(), f32_vals);

        assert!(matches!(Mvx1File::from_bytes(&[]), Err(Mvx1Error::TooShort { .. })));
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(Mvx1File::from_bytes(&bad_magic), Err(Mvx1Error::InvalidMagic(_))));
        let mut bad_ver = bytes.clone();
        bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(Mvx1File::from_bytes(&bad_ver), Err(Mvx1Error::UnsupportedVersion(99))));
        let mut huge_hlen = bytes.clone();
        huge_hlen[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(Mvx1File::from_bytes(&huge_hlen), Err(Mvx1Error::TooShort { .. })));
        assert!(matches!(
            Mvx1File::from_bytes(&bytes[..bytes.len() - 1]),
            Err(Mvx1Error::TensorOutOfBounds { .. })
        ));
    }

    #[test]
    fn fft1024_and_cola_ola_exact_reconstruction() {
        let mut fft = Fft1024::new();
        let mut x = [0.0f32; N_FFT];
        for (n, slot) in x.iter_mut().enumerate() {
            let t = n as f64 / 48_000.0;
            *slot = (0.5 * (TAU * 440.0 * t).sin()
                + 0.3 * (TAU * 1763.5 * t).cos()
                + 0.2 * (TAU * 9123.0 * t).sin()
                + if n == 37 { 0.8 } else { 0.0 }) as f32;
        }
        let mut re = [0.0f32; N_BINS];
        let mut im = [0.0f32; N_BINS];
        fft.rfft_1024(&x, &mut re, &mut im);

        let mut x_rec = [0.0f32; N_FFT];
        fft.irfft_1024(&re, &im, &mut x_rec);
        let max_rt = x.iter().zip(x_rec.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_rt <= 1e-5, "irfft(rfft(x)) error: {max_rt}");

        let n_hops = 20usize;
        let mut sig = vec![0.0f32; n_hops * HOP + N_FFT];
        for (n, s) in sig.iter_mut().enumerate() {
            let t = n as f64 / 48_000.0;
            *s = (0.45 * (TAU * 311.13 * t).sin()
                + 0.35 * (TAU * 1480.0 * t + 0.4).cos()
                + 0.15 * (TAU * 6200.0 * t).sin()) as f32;
        }
        let mut ola = ColaOla1024::new();
        let win = *fft.hann_window();
        let inv_denom = *fft.ola_inv_denom_240();
        let mut reconstructed = Vec::with_capacity(n_hops * HOP);
        let mut frame_in = [0.0f32; N_FFT];
        let mut frame_out = [0.0f32; N_FFT];
        let mut hop_out = [0.0f32; HOP];
        for m in 0..n_hops {
            frame_in.copy_from_slice(&sig[m * HOP..m * HOP + N_FFT]);
            fft.windowed_rfft_1024(&frame_in, &mut re, &mut im);
            fft.irfft_1024(&re, &im, &mut frame_out);
            ola.push_frame(&frame_out, &win, &inv_denom, &mut hop_out);
            reconstructed.extend_from_slice(&hop_out);
        }
        let steady_start = N_FFT - HOP;
        let max_cola = sig[steady_start..reconstructed.len()]
            .iter()
            .zip(reconstructed[steady_start..].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_cola <= 1e-5, "COLA OLA error: {max_cola}");
    }

    #[test]
    fn wavehax_strictly_causal_and_rejects_hostile_dilation() {
        let mvx1_bytes = CausalWavehaxV15::synthetic_v15_mvx1(42).unwrap();
        let mut model_a = CausalWavehaxV15::from_mvx1_bytes(&mvx1_bytes).unwrap();
        let mut model_b = model_a.clone();
        model_b.reset();

        let total_frames = 48usize;
        let t0 = 24usize;
        let mut rng = FastGaussRng::new(777);
        let mut feats_a = vec![[0.0f32; IN_DIM]; total_frames];
        for f in &mut feats_a {
            for (d, v) in f.iter_mut().enumerate() {
                *v = match d {
                    48 => 0.35,
                    49 => 1.0,
                    54 => 0.7,
                    _ => rng.next_gauss() * 0.5,
                };
            }
        }
        let mut feats_b = feats_a.clone();
        for f in feats_b.iter_mut().skip(t0 + 1) {
            for v in f.iter_mut() {
                *v += 5.0 * rng.next_gauss();
            }
            f[49] = 0.0;
        }

        let (mut out_a, mut out_b) = ([0.0f32; HOP], [0.0f32; HOP]);
        let mut diff = 0.0f32;
        let mut peak = 0.0f32;
        for t in 0..total_frames {
            model_a.process_frame(&feats_a[t], &mut out_a);
            model_b.process_frame(&feats_b[t], &mut out_b);
            for i in 0..HOP {
                assert!(out_a[i].is_finite());
                assert!(out_a[i] == 0.0 || out_a[i].abs() >= 1e-30);
                peak = peak.max(out_a[i].abs());
                if t <= t0 {
                    diff = diff.max((out_a[i] - out_b[i]).abs());
                }
            }
        }
        assert_eq!(diff, 0.0, "causality violated: {diff}");
        assert!(peak > 1e-4);

        let mut bad = Mvx1Writer::new("causal_wavehax_v15");
        bad.set_meta_usize("in_dim", IN_DIM);
        bad.set_meta_usize("channels", 16);
        bad.set_meta_usize("kernel_size", 3);
        bad.set_meta_usize_vec("dilations", &[1_000_000]);
        bad.set_meta_usize("mlp_mult", 2);
        let mvx = Mvx1File::from_bytes(&bad.finish().unwrap()).unwrap();
        assert!(matches!(CausalWavehaxV15::from_mvx1(&mvx), Err(Mvx1Error::InvalidConfig(_))));
    }

    #[test]
    fn real_mlx_parity_and_causality_v15() {
        let wp = Path::new(REAL_WAVEHAX_PATH);
        let mp = Path::new(REAL_MAPPER_PATH);
        let fp = Path::new(REAL_FIXTURE_PATH);
        if !wp.exists() || !mp.exists() || !fp.exists() {
            println!("SKIP: real MVX1 parity fixtures absent");
            return;
        }

        let (mut voc, mut mapper) = load_default_v15_paths(wp, mp).expect("load real V15 MVX1");
        let fixture_str = std::fs::read_to_string(fp).expect("read parity fixture");
        let fixture = JsonParser::parse(&fixture_str).expect("parse parity fixture JSON");

        let n_frames = fixture.get("n_frames").and_then(JsonValue::as_usize).unwrap();
        let x_raw_arr = fixture.get("x_raw").and_then(JsonValue::as_array).unwrap();
        let h_wav = json_f32_vec(fixture.get("h_wav").unwrap());
        let n_wav = json_f32_vec(fixture.get("n_wav").unwrap());
        let y_wav_ref = json_f32_vec(fixture.get("y_wav").unwrap());
        let gci_ref = json_f32_vec(fixture.get("gci_pred").unwrap());
        let m_re_last_ref = json_f32_vec(fixture.get("m_re_frame_last").unwrap());
        let m_im_last_ref = json_f32_vec(fixture.get("m_im_frame_last").unwrap());
        let g_noise_last_ref = json_f32_vec(fixture.get("g_noise_frame_last").unwrap());

        let (h_re_frames, h_im_frames) = centered_stft_frames(voc.fft_mut(), &h_wav, n_frames);
        let (n_re_frames, n_im_frames) = centered_stft_frames(voc.fft_mut(), &n_wav, n_frames);

        let mut x_frames = Vec::with_capacity(n_frames);
        let mut y_re_all = Vec::with_capacity(n_frames);
        let mut y_im_all = Vec::with_capacity(n_frames);
        let mut gci_got = Vec::with_capacity(n_frames);
        let mut m_re = [0.0f32; N_BINS];
        let mut m_im = [0.0f32; N_BINS];
        let mut g_noise = [0.0f32; N_BINS];

        for t in 0..n_frames {
            let x_t = json_f32_vec(&x_raw_arr[t]);
            let gci = voc.predict_filters(&x_t, &mut m_re, &mut m_im, &mut g_noise);
            gci_got.push(gci);
            x_frames.push(x_t);

            let mut yr = [0.0f32; N_BINS];
            let mut yi = [0.0f32; N_BINS];
            for k in 0..N_BINS {
                let hr = h_re_frames[t][k];
                let hi = h_im_frames[t][k];
                yr[k] = hr * m_re[k] - hi * m_im[k] + n_re_frames[t][k] * g_noise[k];
                yi[k] = hr * m_im[k] + hi * m_re[k] + n_im_frames[t][k] * g_noise[k];
            }
            yi[0] = 0.0;
            yi[N_BINS - 1] = 0.0;
            y_re_all.push(yr);
            y_im_all.push(yi);
        }

        let y_wav_got = istft_offline_centered(voc.fft_mut(), &y_re_all, &y_im_all);
        let wav_snr = snr_db(&y_wav_ref, &y_wav_got);
        let m_re_snr = snr_db(&m_re_last_ref, &m_re);
        let m_im_snr = snr_db(&m_im_last_ref, &m_im);
        let g_noise_snr = snr_db(&g_noise_last_ref, &g_noise);
        let gci_snr = snr_db(&gci_ref, &gci_got);

        // LiveVoiceMapper real MLX parity.
        let cases = fixture.get("live_mapper_cases").and_then(JsonValue::as_array).unwrap();
        let mut min_mapper_snr = f64::INFINITY;
        for case in cases {
            let sid = case.get("singer_id").and_then(JsonValue::as_usize).unwrap();
            let ctrl_v = json_f32_vec(case.get("ctrl").unwrap());
            let expected = json_f32_vec(case.get("expected_out_53").unwrap());
            let mut ctrl = [0.0f32; 8];
            ctrl.copy_from_slice(&ctrl_v);
            let mut got = [0.0f32; 53];
            mapper.predict_out53(sid, &ctrl, &mut got);
            min_mapper_snr = min_mapper_snr.min(snr_db(&expected, &got));
        }

        // Strict causality proof on real weights (t0 = 15).
        let mut voc_a = voc.clone();
        let mut voc_b = voc.clone();
        voc_a.reset();
        voc_b.reset();
        let t0 = n_frames / 2;
        let (mut oa, mut ob) = ([0.0f32; HOP], [0.0f32; HOP]);
        let mut real_causality_diff = 0.0f32;
        for t in 0..n_frames {
            let mut xb = x_frames[t].clone();
            if t > t0 {
                for v in &mut xb {
                    *v += 7.5;
                }
            }
            voc_a.process_frame(&x_frames[t], &mut oa);
            voc_b.process_frame(&xb, &mut ob);
            if t <= t0 {
                for i in 0..HOP {
                    real_causality_diff = real_causality_diff.max((oa[i] - ob[i]).abs());
                }
            }
        }

        // Quick smoke check on render_live_npc_sequence helper.
        let ctrl_seq = [[0.0f32, 1.0, 0.75, 0.15, 0.10, 0.05, 0.65, 0.25]; 8];
        voc_a.reset();
        let seq_wav = render_live_npc_sequence(&mut voc_a, &mut mapper, 0, &ctrl_seq).unwrap();
        assert_eq!(seq_wav.len(), 8 * HOP);
        assert!(seq_wav.iter().all(|s| s.is_finite()));

        println!(
            "REAL_PARITY wavehax_snr={wav_snr:.2}dB m_re={m_re_snr:.2}dB m_im={m_im_snr:.2}dB g_noise={g_noise_snr:.2}dB gci={gci_snr:.2}dB mapper_min={min_mapper_snr:.2}dB causality_diff={real_causality_diff:.1}"
        );
        assert!(wav_snr >= 95.0, "wavehax MLX parity SNR {wav_snr:.2} dB < 95.0 dB");
        assert!(min_mapper_snr >= 100.0, "mapper MLX parity SNR {min_mapper_snr:.2} dB < 100.0 dB");
        assert_eq!(real_causality_diff, 0.0, "real causality diff {real_causality_diff}");
    }

    #[test]
    #[ignore = "hardware latency benchmark (run with cargo test --release -- --ignored)"]
    fn bench_16_voices_concurrent_single_core() {
        let wp = Path::new(REAL_WAVEHAX_PATH);
        let mp = Path::new(REAL_MAPPER_PATH);
        let (base_voc, mut mapper) = if wp.exists() && mp.exists() {
            load_default_v15_paths(wp, mp).expect("load real V15 MVX1")
        } else {
            let vb = CausalWavehaxV15::synthetic_v15_mvx1(1).unwrap();
            let mb = LiveVoiceMapperV15::synthetic_v15_mvx1(2).unwrap();
            (
                CausalWavehaxV15::from_mvx1_bytes(&vb).unwrap(),
                LiveVoiceMapperV15::from_mvx1_bytes(&mb).unwrap(),
            )
        };

        const N_VOICES: usize = 16;
        const WARMUP: usize = 16;
        const ITERS: usize = 120;

        let mut voices: Vec<CausalWavehaxV15> = (0..N_VOICES)
            .map(|_| {
                let mut v = base_voc.clone();
                v.reset();
                v
            })
            .collect();

        let mut feats = [[0.0f32; IN_DIM]; N_VOICES];
        for v in 0..N_VOICES {
            let pitch = -0.5 + (v as f32) * (1.2 / N_VOICES as f32);
            let ctrl = [pitch, 1.0, 0.78, 0.14, 0.10, 0.10, 0.65, 0.35];
            mapper.predict_frame(v % mapper.config().num_singers, &ctrl, &mut feats[v]);
        }

        let mut out = [0.0f32; HOP];
        // Warmup
        for _ in 0..WARMUP {
            for v in 0..N_VOICES {
                voices[v].process_frame(black_box(&feats[v]), black_box(&mut out));
            }
        }

        // Single-voice p50/p99 (1 core)
        let mut single_us = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let t0 = Instant::now();
            voices[0].process_frame(black_box(&feats[0]), black_box(&mut out));
            single_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        single_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let single_min_ms = single_us[0] * 1e-3;
        let single_p50_ms = single_us[ITERS / 2] * 1e-3;
        let single_p99_ms = single_us[(ITERS * 99) / 100] * 1e-3;
        let rtf_min = single_min_ms / 5.0;
        let rtf_p50 = single_p50_ms / 5.0;
        let x_rt = 1.0 / rtf_p50;

        // 16 concurrent NPC voices on 1 core
        let mut batch16_us = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let t0 = Instant::now();
            for v in 0..N_VOICES {
                voices[v].process_frame(black_box(&feats[v]), black_box(&mut out));
                black_box(out[0]);
            }
            batch16_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        batch16_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let b16_min_ms = batch16_us[0] * 1e-3;
        let b16_p50_ms = batch16_us[ITERS / 2] * 1e-3;
        let b16_p99_ms = batch16_us[(ITERS * 99) / 100] * 1e-3;
        let core_budget_pct = (b16_p50_ms / 5.0) * 100.0;
        let core_budget_min_pct = (b16_min_ms / 5.0) * 100.0;

        println!(
            "BENCH_1C single_min={single_min_ms:.4}ms single_p50={single_p50_ms:.4}ms single_p99={single_p99_ms:.4}ms RTF_min={rtf_min:.5} RTF_p50={rtf_p50:.5} xRT_p50={x_rt:.1}x xRT_min={:.1}x | 16NPC_min={b16_min_ms:.3}ms 16NPC_p50={b16_p50_ms:.3}ms 16NPC_p99={b16_p99_ms:.3}ms core_budget_p50={core_budget_pct:.1}% core_budget_min={core_budget_min_pct:.1}%",
            1.0 / rtf_min
        );
        assert!(
            rtf_min <= 0.05 && rtf_p50 <= 0.10,
            "RTF regression: min={rtf_min:.5} (<=0.05), p50={rtf_p50:.5} (<=0.10; >=20x min, >=10x contended p50)"
        );
    }
}
