//! Pure-Rust, zero-dependency, zero-`unsafe` CMU Pronouncing Dictionary loader
//! with an embedded RFC 1952 gzip + RFC 1951 DEFLATE decompressor.
//!
//! Mirrors `python/talk_lexicon.py` lookup semantics and preserves exact CMUdict
//! vowel stress digits (`0` = unstressed, `1` = primary, `2` = secondary) in a
//! compact 1-byte [`PhoneStress`] representation mapped directly onto
//! [`crate::speak::SPK_ARPABET`] IDs (`0..=38`).
//!
//! Lookup order:
//! 1. Exact lowercase dictionary entry (primary pronunciation; `(2)` variants stripped).
//! 2. Possessive `-'s` stripped recursively + [`with_s`] allomorph.
//! 3. Internal apostrophes stripped + exact entry.
//! 4. Known stem + English inflection endings (`-s`, `-ed`, `-ing`, `-er`, `-ly`).
//! 5. Two-word compound split (minimum 3 characters per side; demotes `1` -> `2` on right).
//! 6. `None` (caller falls back to `g2p::word_to_phonemes`).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::speak::{arpabet_symbol_to_spk_id, spk_id_to_arpabet};

/// Maximum decompressed size accepted by [`gunzip`] (64 MiB guard against corrupt streams).
const MAX_GUNZIP_BYTES: usize = 64 * 1024 * 1024;
/// Primary flat Huffman lookup width (9 bits = 512 entries).
const HUFF_FAST_BITS: u32 = 9;
const HUFF_FAST_SIZE: usize = 1 << HUFF_FAST_BITS;
const HUFF_MAX_BITS: usize = 15;

// `speak::SPK_ARPABET` phoneme IDs used in inflection rules.
const ID_CH: u32 = 7;
const ID_D: u32 = 8;
const ID_ER: u32 = 11;
const ID_F: u32 = 13;
const ID_IH: u32 = 16;
const ID_IY: u32 = 17;
const ID_JH: u32 = 18;
const ID_K: u32 = 19;
const ID_L: u32 = 20;
const ID_NG: u32 = 23;
const ID_P: u32 = 26;
const ID_S: u32 = 28;
const ID_SH: u32 = 29;
const ID_T: u32 = 30;
const ID_TH: u32 = 31;
const ID_Z: u32 = 37;
const ID_ZH: u32 = 38;

/// Compact 1-byte `(spk_id, stress)` entry:
/// - bits `0..=5`: `SPK_ARPABET` phoneme ID (`0..=41`)
/// - bits `6..=7`: stress digit (`0` = unstressed/consonant, `1` = primary, `2` = secondary)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PhoneStress(u8);

impl PhoneStress {
    #[inline]
    pub const fn new(spk_id: u32, stress: u8) -> Self {
        Self(((stress & 0x03) << 6) | ((spk_id as u8) & 0x3F))
    }

    #[inline]
    pub const fn spk_id(self) -> u32 {
        (self.0 & 0x3F) as u32
    }

    #[inline]
    pub const fn stress(self) -> u8 {
        (self.0 >> 6) & 0x03
    }

    #[inline]
    pub fn symbol(self) -> &'static str {
        spk_id_to_arpabet(self.spk_id())
    }

    /// Format as uppercase ARPAbet with optional stress digit (e.g. `"OW1"`, `"K"`).
    pub fn to_arpabet_string(self, include_stress: bool) -> String {
        let sym = self.symbol().to_ascii_uppercase();
        if include_stress {
            format!("{sym}{}", self.stress())
        } else {
            sym
        }
    }
}

/// Loaded CMU Pronouncing Dictionary mapping lowercase ASCII words to primary pronunciations.
#[derive(Clone, Debug)]
pub struct CmuDict {
    entries: HashMap<String, Vec<PhoneStress>>,
}

static DEFAULT_DICT: OnceLock<Option<CmuDict>> = OnceLock::new();

impl CmuDict {
    /// Load and parse a CMUdict file from `path` (auto-detects gzip magic `1F 8B` vs plain text).
    pub fn load_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let raw = fs::read(p)
            .map_err(|e| format!("failed to read CMUdict '{}': {e}", p.display()))?;
        Self::from_bytes(&raw)
            .map_err(|e| format!("failed to parse CMUdict '{}': {e}", p.display()))
    }

    /// Auto-discover and load the default CMUdict file.
    ///
    /// Search order:
    /// 1. `URSULA_CMUDICT` environment variable (if set and non-empty).
    /// 2. `python/data/cmudict.dict.gz` (relative to cwd, `CARGO_MANIFEST_DIR/../..`, or executable ancestors).
    /// 3. `data/cmudict.dict.gz` (relative to cwd, `CARGO_MANIFEST_DIR/../..`, or executable ancestors).
    pub fn load_default() -> Result<Self, String> {
        if let Some(path) = find_default_dict_path() {
            return Self::load_path(path);
        }
        Err("CMUdict file not found (checked URSULA_CMUDICT, python/data/cmudict.dict.gz, data/cmudict.dict.gz)".to_string())
    }

    /// Parse CMUdict from raw bytes (gzip-compressed if starting with `0x1F 0x8B`, else UTF-8 text).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() >= 2 && bytes[0] == 0x1F && bytes[1] == 0x8B {
            let decompressed = gunzip(bytes)?;
            let text = std::str::from_utf8(&decompressed)
                .map_err(|e| format!("decompressed CMUdict is not valid UTF-8: {e}"))?;
            Self::from_str(text)
        } else {
            let text = std::str::from_utf8(bytes)
                .map_err(|e| format!("CMUdict is not valid UTF-8: {e}"))?;
            Self::from_str(text)
        }
    }

    /// Parse plain-text `cmudict.dict` contents, stripping `#` comments and keeping the
    /// primary pronunciation when alternate `(2)`/`(3)` variants appear.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(text: &str) -> Result<Self, String> {
        let mut entries: HashMap<String, Vec<PhoneStress>> = HashMap::with_capacity(131_072);
        for line in text.lines() {
            let body = match line.split_once('#') {
                Some((head, _)) => head,
                None => line,
            };
            let mut parts = body.split_whitespace();
            let Some(raw_word) = parts.next() else {
                continue;
            };
            let stripped = strip_variant_suffix(raw_word);
            if stripped.is_empty() {
                continue;
            }
            if stripped.bytes().any(|b| b.is_ascii_uppercase()) {
                let key = stripped.to_ascii_lowercase();
                if entries.contains_key(&key) {
                    continue;
                }
                let phones = collect_phones(parts);
                if !phones.is_empty() {
                    entries.insert(key, phones);
                }
            } else {
                if entries.contains_key(stripped) {
                    continue;
                }
                let phones = collect_phones(parts);
                if !phones.is_empty() {
                    entries.insert(stripped.to_owned(), phones);
                }
            }
        }
        Ok(Self { entries })
    }

    /// Number of unique primary word entries loaded.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Exact dictionary lookup (ASCII case-insensitive), bypassing morphology/compounds.
    pub fn get_exact(&self, word: &str) -> Option<&[PhoneStress]> {
        if word.is_ascii() {
            if word.bytes().any(|b| b.is_ascii_uppercase()) {
                let lower = word.to_ascii_lowercase();
                self.entries.get(&lower).map(Vec::as_slice)
            } else {
                self.entries.get(word).map(Vec::as_slice)
            }
        } else {
            None
        }
    }

    /// Full pronunciation lookup matching `python/talk_lexicon.py::pronounce`.
    pub fn lookup(&self, word_raw: &str) -> Option<Vec<PhoneStress>> {
        self.lookup_inner(word_raw, 0)
    }

    fn lookup_inner(&self, word_raw: &str, depth: u8) -> Option<Vec<PhoneStress>> {
        if depth > 2 {
            return None;
        }
        let replaced = word_raw.replace('\u{2019}', "'");
        let lower = replaced.to_ascii_lowercase();
        let trimmed = lower.trim_matches('\'');
        if trimmed.is_empty() || !trimmed.is_ascii() {
            return None;
        }
        if let Some(found) = self.entries.get(trimmed) {
            return Some(found.clone());
        }
        if let Some(stem) = trimmed.strip_suffix("'s") {
            if let Some(p) = self.lookup_inner(stem, depth + 1) {
                return Some(with_s(&p));
            }
        }
        let w: String = trimmed.chars().filter(|&c| c != '\'').collect();
        if w.is_empty() {
            return None;
        }
        if let Some(found) = self.entries.get(&w) {
            return Some(found.clone());
        }

        // Inflection endings matching `python/talk_lexicon.py`.
        if let Some(stem) = w.strip_suffix('s') {
            if stem.len() >= 3 {
                if let Some(p) = self.find_s_stem(stem) {
                    return Some(with_s(p));
                }
            }
        }
        if let Some(stem) = w.strip_suffix("ed") {
            if stem.len() >= 3 {
                if let Some(p) = self.find_inflection_stem(stem) {
                    return Some(with_ed(p));
                }
            }
        }
        if let Some(stem) = w.strip_suffix("ing") {
            if stem.len() >= 3 {
                if let Some(p) = self.find_inflection_stem(stem) {
                    let mut out = Vec::with_capacity(p.len() + 2);
                    out.extend_from_slice(p);
                    out.push(PhoneStress::new(ID_IH, 0));
                    out.push(PhoneStress::new(ID_NG, 0));
                    return Some(out);
                }
            }
        }
        if let Some(stem) = w.strip_suffix("er") {
            if stem.len() >= 3 {
                if let Some(p) = self.find_inflection_stem(stem) {
                    let mut out = Vec::with_capacity(p.len() + 1);
                    out.extend_from_slice(p);
                    out.push(PhoneStress::new(ID_ER, 0));
                    return Some(out);
                }
            }
        }
        if let Some(stem) = w.strip_suffix("ly") {
            if stem.len() >= 3 {
                if let Some(p) = self.find_inflection_stem(stem) {
                    let mut out = Vec::with_capacity(p.len() + 2);
                    if p.last().map(|x| x.spk_id()) == Some(ID_L) {
                        out.extend_from_slice(&p[..p.len() - 1]);
                    } else {
                        out.extend_from_slice(p);
                    }
                    out.push(PhoneStress::new(ID_L, 0));
                    out.push(PhoneStress::new(ID_IY, 0));
                    return Some(out);
                }
            }
        }

        // Compound two-word split (minimum 3 ASCII characters per side).
        if w.is_ascii() && w.len() >= 6 {
            for cut in (3..=w.len() - 3).rev() {
                let a = &w[..cut];
                let b = &w[cut..];
                if let (Some(pa), Some(pb)) = (self.entries.get(a), self.entries.get(b)) {
                    let mut out = Vec::with_capacity(pa.len() + pb.len());
                    out.extend_from_slice(pa);
                    for &ps in pb {
                        let s = if ps.stress() == 1 { 2 } else { ps.stress() };
                        out.push(PhoneStress::new(ps.spk_id(), s));
                    }
                    return Some(out);
                }
            }
        }

        None
    }

    fn find_s_stem(&self, stem: &str) -> Option<&[PhoneStress]> {
        if let Some(p) = self.entries.get(stem) {
            return Some(p.as_slice());
        }
        if let Some(base) = stem.strip_suffix('e') {
            if let Some(p) = self.entries.get(base) {
                return Some(p.as_slice());
            }
            if base.is_ascii() && !base.is_empty() {
                let mut y_form = String::with_capacity(base.len());
                y_form.push_str(&base[..base.len() - 1]);
                y_form.push('y');
                if let Some(p) = self.entries.get(&y_form) {
                    return Some(p.as_slice());
                }
            }
        }
        None
    }

    fn find_inflection_stem(&self, stem: &str) -> Option<&[PhoneStress]> {
        if let Some(p) = self.entries.get(stem) {
            return Some(p.as_slice());
        }
        let mut with_e = String::with_capacity(stem.len() + 1);
        with_e.push_str(stem);
        with_e.push('e');
        if let Some(p) = self.entries.get(&with_e) {
            return Some(p.as_slice());
        }
        let bytes = stem.as_bytes();
        if bytes.len() > 2
            && bytes[bytes.len() - 1].is_ascii_alphabetic()
            && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
        {
            if let Some(p) = self.entries.get(&stem[..stem.len() - 1]) {
                return Some(p.as_slice());
            }
        }
        if let Some(prefix) = stem.strip_suffix('i') {
            let mut y_form = String::with_capacity(prefix.len() + 1);
            y_form.push_str(prefix);
            y_form.push('y');
            if let Some(p) = self.entries.get(&y_form) {
                return Some(p.as_slice());
            }
        }
        None
    }
}

/// Return the lazily initialized process-global default [`CmuDict`], if available on disk.
pub fn global() -> Option<&'static CmuDict> {
    DEFAULT_DICT
        .get_or_init(|| CmuDict::load_default().ok())
        .as_ref()
}

/// Look up a word in the lazily cached global [`CmuDict`].
pub fn lookup_global(word: &str) -> Option<Vec<PhoneStress>> {
    global()?.lookup(word)
}

/// Locate the default `cmudict.dict.gz` path following discovery precedence.
pub fn find_default_dict_path() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("URSULA_CMUDICT") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }

    const REL_CANDIDATES: [&str; 2] = ["python/data/cmudict.dict.gz", "data/cmudict.dict.gz"];

    for rel in REL_CANDIDATES {
        let p = PathBuf::from(rel);
        if p.is_file() {
            return Some(p);
        }
    }

    let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for ancestor in manifest_root.ancestors().take(4) {
        for rel in REL_CANDIDATES {
            let p = ancestor.join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().take(6) {
            for rel in REL_CANDIDATES {
                let p = ancestor.join(rel);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }

    None
}

#[inline]
fn is_unvoiced(id: u32) -> bool {
    matches!(id, ID_P | ID_T | ID_K | ID_F | ID_TH)
}

#[inline]
fn is_hiss(id: u32) -> bool {
    matches!(id, ID_S | ID_Z | ID_SH | ID_ZH | ID_CH | ID_JH)
}

fn with_s(phones: &[PhoneStress]) -> Vec<PhoneStress> {
    let mut out = Vec::with_capacity(phones.len() + 2);
    out.extend_from_slice(phones);
    if let Some(&last) = phones.last() {
        let lid = last.spk_id();
        if is_hiss(lid) {
            out.push(PhoneStress::new(ID_IH, 0));
            out.push(PhoneStress::new(ID_Z, 0));
        } else if is_unvoiced(lid) {
            out.push(PhoneStress::new(ID_S, 0));
        } else {
            out.push(PhoneStress::new(ID_Z, 0));
        }
    }
    out
}

fn with_ed(phones: &[PhoneStress]) -> Vec<PhoneStress> {
    let mut out = Vec::with_capacity(phones.len() + 2);
    out.extend_from_slice(phones);
    if let Some(&last) = phones.last() {
        let lid = last.spk_id();
        if lid == ID_T || lid == ID_D {
            out.push(PhoneStress::new(ID_IH, 0));
            out.push(PhoneStress::new(ID_D, 0));
        } else if is_unvoiced(lid) || matches!(lid, ID_S | ID_SH | ID_CH) {
            out.push(PhoneStress::new(ID_T, 0));
        } else {
            out.push(PhoneStress::new(ID_D, 0));
        }
    }
    out
}

/// Strip trailing `(<digits>)` alternate-pronunciation suffix (e.g. `"tomato(2)"` -> `"tomato"`).
fn strip_variant_suffix(word: &str) -> &str {
    if let Some(without_close) = word.strip_suffix(')') {
        if let Some(open_idx) = without_close.rfind('(') {
            let digits = &without_close[open_idx + 1..];
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                return &without_close[..open_idx];
            }
        }
    }
    word
}

#[inline]
fn collect_phones<'a>(parts: impl Iterator<Item = &'a str>) -> Vec<PhoneStress> {
    let mut phones = Vec::with_capacity(8);
    for tok in parts {
        if let Some(ps) = parse_phone_stress(tok) {
            phones.push(ps);
        }
    }
    phones
}

#[inline]
fn fast_cmu_spk_id(base: &str) -> u32 {
    let bytes = base.as_bytes();
    match bytes.len() {
        1 => match bytes[0].to_ascii_uppercase() {
            b'B' => 6,
            b'D' => 8,
            b'F' => 13,
            b'G' => 14,
            b'K' => 19,
            b'L' => 20,
            b'M' => 21,
            b'N' => 22,
            b'P' => 26,
            b'R' => 27,
            b'S' => 28,
            b'T' => 30,
            b'V' => 34,
            b'W' => 35,
            b'Y' => 36,
            b'Z' => 37,
            _ => arpabet_symbol_to_spk_id(base),
        },
        2 => match [bytes[0].to_ascii_uppercase(), bytes[1].to_ascii_uppercase()] {
            [b'A', b'A'] => 0,
            [b'A', b'E'] => 1,
            [b'A', b'H'] => 2,
            [b'A', b'O'] => 3,
            [b'A', b'W'] => 4,
            [b'A', b'Y'] => 5,
            [b'C', b'H'] => 7,
            [b'D', b'H'] => 9,
            [b'E', b'H'] => 10,
            [b'E', b'R'] => 11,
            [b'E', b'Y'] => 12,
            [b'H', b'H'] => 15,
            [b'I', b'H'] => 16,
            [b'I', b'Y'] => 17,
            [b'J', b'H'] => 18,
            [b'N', b'G'] => 23,
            [b'O', b'W'] => 24,
            [b'O', b'Y'] => 25,
            [b'S', b'H'] => 29,
            [b'T', b'H'] => 31,
            [b'U', b'H'] => 32,
            [b'U', b'W'] => 33,
            [b'Z', b'H'] => 38,
            _ => arpabet_symbol_to_spk_id(base),
        },
        _ => arpabet_symbol_to_spk_id(base),
    }
}

fn parse_phone_stress(tok: &str) -> Option<PhoneStress> {
    if tok.is_empty() {
        return None;
    }
    let bytes = tok.as_bytes();
    let last = *bytes.last()?;
    let (base, stress) = if matches!(last, b'0' | b'1' | b'2') {
        (&tok[..tok.len() - 1], last - b'0')
    } else if last.is_ascii_digit() {
        (&tok[..tok.len() - 1], 0)
    } else {
        (tok, 0)
    };
    if base.is_empty() {
        return None;
    }
    let spk_id = fast_cmu_spk_id(base);
    if spk_id >= 39 {
        return None;
    }
    Some(PhoneStress::new(spk_id, stress))
}

// ---------------------------------------------------------------------------
// Pure-Rust, zero-unsafe RFC 1952 gzip + RFC 1951 DEFLATE decompressor
// ---------------------------------------------------------------------------

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut j = 0;
        while j < 8 {
            if (c & 1) != 0 {
                c = (c >> 1) ^ 0xEDB8_8320;
            } else {
                c >>= 1;
            }
            j += 1;
        }
        table[i as usize] = c;
        i += 1;
    }
    table
};

/// Compute IEEE 802.3 CRC-32 (`0xEDB8_8320`) matching gzip trailer verification.
fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        let idx = ((crc ^ b as u32) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

/// Decompress a single-member RFC 1952 gzip stream with full CRC-32 and ISIZE verification.
pub fn gunzip(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.len() < 18 {
        return Err(format!("gzip input too short ({} bytes, need >= 18)", input.len()));
    }
    if input[0] != 0x1F || input[1] != 0x8B {
        return Err("invalid gzip magic bytes".to_string());
    }
    if input[2] != 8 {
        return Err(format!("unsupported gzip compression method {} (expected 8/DEFLATE)", input[2]));
    }
    let flags = input[3];
    if (flags & 0xE0) != 0 {
        return Err(format!("invalid reserved gzip header flags 0x{flags:02X}"));
    }

    let mut pos = 10usize;
    let trailer_limit = input.len() - 8;

    // FEXTRA
    if (flags & 0x04) != 0 {
        if pos + 2 > trailer_limit {
            return Err("truncated gzip FEXTRA length".to_string());
        }
        let xlen = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
        pos += 2;
        if pos + xlen > trailer_limit {
            return Err("truncated gzip FEXTRA payload".to_string());
        }
        pos += xlen;
    }
    // FNAME
    if (flags & 0x08) != 0 {
        while pos < trailer_limit && input[pos] != 0 {
            pos += 1;
        }
        if pos >= trailer_limit {
            return Err("unterminated gzip FNAME".to_string());
        }
        pos += 1;
    }
    // FCOMMENT
    if (flags & 0x10) != 0 {
        while pos < trailer_limit && input[pos] != 0 {
            pos += 1;
        }
        if pos >= trailer_limit {
            return Err("unterminated gzip FCOMMENT".to_string());
        }
        pos += 1;
    }
    // FHCRC
    if (flags & 0x02) != 0 {
        if pos + 2 > trailer_limit {
            return Err("truncated gzip FHCRC".to_string());
        }
        pos += 2;
    }

    if pos >= trailer_limit {
        return Err("empty gzip DEFLATE payload".to_string());
    }

    let isize_hint = u32::from_le_bytes([
        input[input.len() - 4],
        input[input.len() - 3],
        input[input.len() - 2],
        input[input.len() - 1],
    ]) as usize;
    let prealloc = isize_hint
        .min(input.len().saturating_mul(16))
        .min(MAX_GUNZIP_BYTES);

    let (out, end_pos) = inflate(&input[pos..], prealloc)?;
    let trailer_pos = pos + end_pos;
    if trailer_pos + 8 > input.len() {
        return Err("truncated gzip trailer".to_string());
    }
    let expected_crc = u32::from_le_bytes([
        input[trailer_pos],
        input[trailer_pos + 1],
        input[trailer_pos + 2],
        input[trailer_pos + 3],
    ]);
    let expected_isize = u32::from_le_bytes([
        input[trailer_pos + 4],
        input[trailer_pos + 5],
        input[trailer_pos + 6],
        input[trailer_pos + 7],
    ]);

    let actual_crc = crc32_ieee(&out);
    if actual_crc != expected_crc {
        return Err(format!(
            "gzip CRC-32 mismatch: expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}"
        ));
    }
    let actual_isize = out.len() as u32;
    if actual_isize != expected_isize {
        return Err(format!(
            "gzip ISIZE mismatch: expected {expected_isize}, got {actual_isize}"
        ));
    }

    Ok(out)
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bit_count <= 56 && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        debug_assert!(n <= 24);
        if n == 0 {
            return Ok(0);
        }
        if self.bit_count < n {
            self.fill();
            if self.bit_count < n {
                return Err("unexpected EOF in DEFLATE bitstream".to_string());
            }
        }
        let mask = (1u64 << n) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    #[inline]
    fn align_to_byte(&mut self) {
        let drop_bits = self.bit_count & 7;
        self.bit_buf >>= drop_bits;
        self.bit_count -= drop_bits;
        let whole_bytes = (self.bit_count / 8) as usize;
        self.byte_pos -= whole_bytes;
        self.bit_buf = 0;
        self.bit_count = 0;
    }

    #[inline]
    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        debug_assert_eq!(self.bit_count, 0);
        if self.byte_pos + 2 > self.data.len() {
            return Err("unexpected EOF reading stored DEFLATE header".to_string());
        }
        let v = u16::from_le_bytes([self.data[self.byte_pos], self.data[self.byte_pos + 1]]);
        self.byte_pos += 2;
        Ok(v)
    }

    #[inline]
    fn read_slice_aligned(&mut self, len: usize) -> Result<&'a [u8], String> {
        debug_assert_eq!(self.bit_count, 0);
        if self.byte_pos + len > self.data.len() {
            return Err("unexpected EOF reading stored DEFLATE block".to_string());
        }
        let s = &self.data[self.byte_pos..self.byte_pos + len];
        self.byte_pos += len;
        Ok(s)
    }
}

#[inline]
fn reverse_bits(mut code: u32, len: u32) -> usize {
    let mut rev = 0u32;
    for _ in 0..len {
        rev = (rev << 1) | (code & 1);
        code >>= 1;
    }
    rev as usize
}

/// Canonical DEFLATE Huffman decoder with a 9-bit flat fast-path lookup table.
struct Huffman {
    /// Entry packs `(symbol << 4) | bit_len` when `bit_len != 0`.
    fast: [u16; HUFF_FAST_SIZE],
    counts: [u16; HUFF_MAX_BITS + 1],
    symbols: Vec<u16>,
    max_bits: u32,
}

impl Huffman {
    fn from_lengths(lengths: &[u8], allow_empty: bool) -> Result<Self, String> {
        let mut counts = [0u16; HUFF_MAX_BITS + 1];
        let mut max_bits = 0u32;
        for &len in lengths {
            if len as usize > HUFF_MAX_BITS {
                return Err(format!("Huffman code length {len} exceeds {HUFF_MAX_BITS}"));
            }
            if len > 0 {
                counts[len as usize] += 1;
                if (len as u32) > max_bits {
                    max_bits = len as u32;
                }
            }
        }
        if max_bits == 0 {
            if allow_empty {
                return Ok(Self {
                    fast: [0; HUFF_FAST_SIZE],
                    counts,
                    symbols: Vec::new(),
                    max_bits: 0,
                });
            }
            return Err("empty Huffman tree".to_string());
        }

        // Check for oversubscribed tree and compute canonical first code per length.
        let mut left = 1i32;
        let mut next_code = [0u32; HUFF_MAX_BITS + 1];
        let mut code = 0u32;
        for bits in 1..=HUFF_MAX_BITS {
            left <<= 1;
            left -= counts[bits] as i32;
            if left < 0 {
                return Err("oversubscribed DEFLATE Huffman tree".to_string());
            }
            code = (code + counts[bits - 1] as u32) << 1;
            next_code[bits] = code;
        }

        // Canonical symbol table ordered by (code length, symbol value).
        let mut offsets = [0usize; HUFF_MAX_BITS + 1];
        let mut total = 0usize;
        for bits in 1..=HUFF_MAX_BITS {
            offsets[bits] = total;
            total += counts[bits] as usize;
        }
        let mut symbols = vec![0u16; total];
        let mut fast = [0u16; HUFF_FAST_SIZE];
        let mut cursor = offsets;

        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let l = len as usize;
            let sym_u16 = sym as u16;
            symbols[cursor[l]] = sym_u16;
            cursor[l] += 1;

            let c = next_code[l];
            next_code[l] += 1;
            if len as u32 <= HUFF_FAST_BITS {
                let rev = reverse_bits(c, len as u32);
                let step = 1usize << len;
                let packed = (sym_u16 << 4) | (len as u16);
                let mut idx = rev;
                while idx < HUFF_FAST_SIZE {
                    fast[idx] = packed;
                    idx += step;
                }
            }
        }

        Ok(Self {
            fast,
            counts,
            symbols,
            max_bits,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        if self.max_bits == 0 {
            return Err("attempted to decode from empty Huffman tree".to_string());
        }
        if self.bit_need_fill(br) {
            br.fill();
        }
        if br.bit_count >= HUFF_FAST_BITS {
            let packed = self.fast[(br.bit_buf as usize) & (HUFF_FAST_SIZE - 1)];
            if packed != 0 {
                let len = (packed & 0x0F) as u32;
                br.bit_buf >>= len;
                br.bit_count -= len;
                return Ok(packed >> 4);
            }
        } else if br.bit_count > 0 {
            let packed = self.fast[(br.bit_buf as usize) & (HUFF_FAST_SIZE - 1)];
            if packed != 0 {
                let len = (packed & 0x0F) as u32;
                if len <= br.bit_count {
                    br.bit_buf >>= len;
                    br.bit_count -= len;
                    return Ok(packed >> 4);
                }
            }
        }

        // Slow canonical walk for codes longer than HUFF_FAST_BITS (10..=15).
        let mut code = 0u32;
        let mut first = 0u32;
        let mut index = 0usize;
        for bits in 1..=self.max_bits {
            let bit = br.read_bits(1)?;
            code |= bit;
            let count = self.counts[bits as usize] as u32;
            if code < first + count {
                let sym_idx = index + (code - first) as usize;
                return self
                    .symbols
                    .get(sym_idx)
                    .copied()
                    .ok_or_else(|| "corrupt DEFLATE Huffman symbol index".to_string());
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid DEFLATE Huffman code".to_string())
    }

    #[inline]
    fn bit_need_fill(&self, br: &BitReader<'_>) -> bool {
        br.bit_count < HUFF_MAX_BITS as u32
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];
const CODE_LEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn fixed_huffman_tables() -> Result<(Huffman, Huffman), String> {
    let mut ll = [0u8; 288];
    for len in &mut ll[0..=143] {
        *len = 8;
    }
    for len in &mut ll[144..=255] {
        *len = 9;
    }
    for len in &mut ll[256..=279] {
        *len = 7;
    }
    for len in &mut ll[280..=287] {
        *len = 8;
    }
    let dist = [5u8; 32];
    Ok((
        Huffman::from_lengths(&ll, false)?,
        Huffman::from_lengths(&dist, false)?,
    ))
}

fn dynamic_huffman_tables(br: &mut BitReader<'_>) -> Result<(Huffman, Huffman), String> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err(format!(
            "invalid dynamic DEFLATE table sizes: hlit={hlit}, hdist={hdist}"
        ));
    }

    let mut cl_lengths = [0u8; 19];
    for &slot in CODE_LEN_ORDER.iter().take(hclen) {
        cl_lengths[slot] = br.read_bits(3)? as u8;
    }
    let cl_huff = Huffman::from_lengths(&cl_lengths, false)?;

    let total = hlit + hdist;
    let mut all_lengths = Vec::with_capacity(total);
    while all_lengths.len() < total {
        let sym = cl_huff.decode(br)?;
        match sym {
            0..=15 => all_lengths.push(sym as u8),
            16 => {
                let Some(&prev) = all_lengths.last() else {
                    return Err("DEFLATE repeat code 16 with no previous length".to_string());
                };
                let repeat = br.read_bits(2)? as usize + 3;
                if all_lengths.len() + repeat > total {
                    return Err("DEFLATE repeat code 16 overflows table".to_string());
                }
                all_lengths.resize(all_lengths.len() + repeat, prev);
            }
            17 => {
                let repeat = br.read_bits(3)? as usize + 3;
                if all_lengths.len() + repeat > total {
                    return Err("DEFLATE repeat code 17 overflows table".to_string());
                }
                all_lengths.resize(all_lengths.len() + repeat, 0);
            }
            18 => {
                let repeat = br.read_bits(7)? as usize + 11;
                if all_lengths.len() + repeat > total {
                    return Err("DEFLATE repeat code 18 overflows table".to_string());
                }
                all_lengths.resize(all_lengths.len() + repeat, 0);
            }
            other => return Err(format!("invalid DEFLATE code-length symbol {other}")),
        }
    }

    let ll_lengths = &all_lengths[..hlit];
    let dist_lengths = &all_lengths[hlit..];
    if ll_lengths[256] == 0 {
        return Err("DEFLATE literal/length tree missing end-of-block symbol 256".to_string());
    }
    let ll_huff = Huffman::from_lengths(ll_lengths, false)?;
    let dist_huff = Huffman::from_lengths(dist_lengths, true)?;
    Ok((ll_huff, dist_huff))
}

fn decode_huffman_block(
    br: &mut BitReader<'_>,
    ll_huff: &Huffman,
    dist_huff: &Huffman,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    loop {
        let sym = ll_huff.decode(br)?;
        if sym < 256 {
            if out.len() >= MAX_GUNZIP_BYTES {
                return Err("gzip output exceeds safety limit".to_string());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else if sym <= 285 {
            let l_idx = (sym - 257) as usize;
            let extra = LEN_EXTRA[l_idx] as u32;
            let length = LEN_BASE[l_idx] as usize + br.read_bits(extra)? as usize;

            let d_sym = dist_huff.decode(br)? as usize;
            if d_sym >= 30 {
                return Err(format!("invalid DEFLATE distance symbol {d_sym}"));
            }
            let d_extra = DIST_EXTRA[d_sym] as u32;
            let dist = DIST_BASE[d_sym] as usize + br.read_bits(d_extra)? as usize;
            if dist == 0 || dist > out.len() {
                return Err(format!(
                    "invalid DEFLATE backreference distance {dist} (output len {})",
                    out.len()
                ));
            }
            if out.len() + length > MAX_GUNZIP_BYTES {
                return Err("gzip output exceeds safety limit".to_string());
            }
            out.reserve(length);
            for _ in 0..length {
                let b = out[out.len() - dist];
                out.push(b);
            }
        } else {
            return Err(format!("invalid DEFLATE literal/length symbol {sym}"));
        }
    }
}

/// Inflate an RFC 1951 DEFLATE stream, returning `(output, bytes_consumed)`.
fn inflate(data: &[u8], prealloc: usize) -> Result<(Vec<u8>, usize), String> {
    let mut br = BitReader::new(data);
    let mut out = Vec::with_capacity(prealloc);

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_to_byte();
                let len = br.read_u16_aligned()?;
                let nlen = br.read_u16_aligned()?;
                if len != !nlen {
                    return Err(format!(
                        "corrupt stored DEFLATE block length check: len=0x{len:04X}, nlen=0x{nlen:04X}"
                    ));
                }
                let n = len as usize;
                if out.len() + n > MAX_GUNZIP_BYTES {
                    return Err("gzip output exceeds safety limit".to_string());
                }
                out.extend_from_slice(br.read_slice_aligned(n)?);
            }
            1 => {
                let (ll_huff, dist_huff) = fixed_huffman_tables()?;
                decode_huffman_block(&mut br, &ll_huff, &dist_huff, &mut out)?;
            }
            2 => {
                let (ll_huff, dist_huff) = dynamic_huffman_tables(&mut br)?;
                decode_huffman_block(&mut br, &ll_huff, &dist_huff, &mut out)?;
            }
            other => {
                return Err(format!("reserved DEFLATE block type {other}"));
            }
        }
        if bfinal != 0 {
            break;
        }
    }

    br.align_to_byte();
    Ok((out, br.byte_pos))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn fmt_phones(phones: &[PhoneStress]) -> Vec<String> {
        const VOWELS: [u32; 15] = [0, 1, 2, 3, 4, 5, 10, 11, 12, 16, 17, 24, 25, 32, 33];
        phones
            .iter()
            .map(|ps| {
                let is_v = VOWELS.contains(&ps.spk_id());
                ps.to_arpabet_string(is_v)
            })
            .collect()
    }

    fn load_repo_dict() -> CmuDict {
        let path = find_default_dict_path().expect("expected python/data/cmudict.dict.gz to exist");
        CmuDict::load_path(path).expect("failed to load real cmudict.dict.gz")
    }

    #[test]
    fn test_real_cmudict_parse_and_tricky_words() {
        let path = find_default_dict_path().expect("expected python/data/cmudict.dict.gz");
        let t0 = Instant::now();
        let dict = CmuDict::load_path(&path).expect("failed to parse cmudict.dict.gz");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(
            dict.len() > 120_000,
            "expected >120k primary entries, got {}",
            dict.len()
        );
        eprintln!(
            "cmudict: loaded {} primary words from {} in {:.2} ms",
            dict.len(),
            path.display(),
            elapsed_ms
        );

        let cases: [(&str, &[&str]); 15] = [
            ("police", &["P", "AH0", "L", "IY1", "S"]),
            ("knife", &["N", "AY1", "F"]),
            ("knight", &["N", "AY1", "T"]),
            ("through", &["TH", "R", "UW1"]),
            ("thought", &["TH", "AO1", "T"]),
            ("listen", &["L", "IH1", "S", "AH0", "N"]),
            ("castle", &["K", "AE1", "S", "AH0", "L"]),
            ("colonel", &["K", "ER1", "N", "AH0", "L"]),
            ("wednesday", &["W", "EH1", "N", "Z", "D", "IY0"]),
            ("island", &["AY1", "L", "AH0", "N", "D"]),
            ("sourdough", &["S", "AW1", "ER0", "D", "OW2"]),
            ("plough", &["P", "L", "AW1"]),
            ("receipt", &["R", "IH0", "S", "IY1", "T"]),
            ("debt", &["D", "EH1", "T"]),
            ("subtle", &["S", "AH1", "T", "AH0", "L"]),
        ];

        for (word, want) in cases {
            let got = dict
                .lookup(word)
                .unwrap_or_else(|| panic!("missing word '{word}'"));
            let got_strs = fmt_phones(&got);
            let want_strs: Vec<String> = want.iter().map(|s| (*s).to_string()).collect();
            assert_eq!(got_strs, want_strs, "mismatch for '{word}'");
            // Case-insensitive parity
            let upper = dict.lookup(&word.to_ascii_uppercase()).unwrap();
            assert_eq!(got, upper, "uppercase mismatch for '{word}'");
        }
    }

    #[test]
    fn test_variant_stripping_keeps_primary() {
        let txt = "\
# comment line
tomato T AH0 M EY1 T OW0 # inline note
tomato(2) T AH0 M AA1 T OW0
read R EH1 D
read(2) R IY1 D
";
        let dict = CmuDict::from_str(txt).expect("parse failed");
        assert_eq!(dict.len(), 2);
        assert_eq!(
            fmt_phones(&dict.lookup("tomato").unwrap()),
            vec!["T", "AH0", "M", "EY1", "T", "OW0"]
        );
        assert_eq!(
            fmt_phones(&dict.lookup("read").unwrap()),
            vec!["R", "EH1", "D"]
        );
    }

    #[test]
    fn test_morphology_and_compounds() {
        let dict = load_repo_dict();

        // Force inflection/compound paths using a compact test dict so known CMU entries don't shadow them.
        let mini = CmuDict::from_str(
            "\
hop HH AA1 P
bake B EY1 K
try T R AY1
watch W AA1 CH
walk W AO1 K
wait W EY1 T
quick K W IH1 K
final F AY1 N AH0 L
sword S AO1 R D
smith S M IH1 TH
knight N AY1 T
",
        )
        .unwrap();

        // -s allomorphs: unvoiced /S/, voiced /Z/, hiss /IH0 Z/
        assert_eq!(fmt_phones(&mini.lookup("hops").unwrap()), vec!["HH", "AA1", "P", "S"]);
        assert_eq!(fmt_phones(&mini.lookup("bakes").unwrap()), vec!["B", "EY1", "K", "S"]);
        assert_eq!(fmt_phones(&mini.lookup("tries").unwrap()), vec!["T", "R", "AY1", "Z"]);
        assert_eq!(fmt_phones(&mini.lookup("watches").unwrap()), vec!["W", "AA1", "CH", "IH0", "Z"]);
        // -'s possessive (ASCII and curly apostrophe)
        assert_eq!(fmt_phones(&mini.lookup("knight's").unwrap()), vec!["N", "AY1", "T", "S"]);
        assert_eq!(fmt_phones(&mini.lookup("knight\u{2019}s").unwrap()), vec!["N", "AY1", "T", "S"]);
        assert_eq!(fmt_phones(&mini.lookup("watch's").unwrap()), vec!["W", "AA1", "CH", "IH0", "Z"]);
        // -ed allomorphs: /T/, /D/, /IH0 D/
        assert_eq!(fmt_phones(&mini.lookup("walked").unwrap()), vec!["W", "AO1", "K", "T"]);
        assert_eq!(fmt_phones(&mini.lookup("hopped").unwrap()), vec!["HH", "AA1", "P", "T"]);
        assert_eq!(fmt_phones(&mini.lookup("waited").unwrap()), vec!["W", "EY1", "T", "IH0", "D"]);
        assert_eq!(fmt_phones(&mini.lookup("tried").unwrap()), vec!["T", "R", "AY1", "D"]);
        // -ing (double-consonant stem + silent-e stem)
        assert_eq!(fmt_phones(&mini.lookup("hopping").unwrap()), vec!["HH", "AA1", "P", "IH0", "NG"]);
        assert_eq!(fmt_phones(&mini.lookup("baking").unwrap()), vec!["B", "EY1", "K", "IH0", "NG"]);
        // -er
        assert_eq!(fmt_phones(&mini.lookup("walker").unwrap()), vec!["W", "AO1", "K", "ER0"]);
        // -ly (including trailing L dedup on "final" -> "finally")
        assert_eq!(fmt_phones(&mini.lookup("quickly").unwrap()), vec!["K", "W", "IH1", "K", "L", "IY0"]);
        assert_eq!(fmt_phones(&mini.lookup("finally").unwrap()), vec!["F", "AY1", "N", "AH0", "L", "IY0"]);
        // compound split demoting second primary stress (1 -> 2)
        assert_eq!(
            fmt_phones(&mini.lookup("swordsmith").unwrap()),
            vec!["S", "AO1", "R", "D", "S", "M", "IH2", "TH"]
        );
        // unknown word -> None
        assert!(mini.lookup("zzzqqq").is_none());

        // Real-dict morphology + compound spot checks
        assert_eq!(
            fmt_phones(&dict.lookup("watchknight").unwrap()),
            vec!["W", "AA1", "CH", "N", "AY2", "T"]
        );
        assert_eq!(
            fmt_phones(&dict.lookup("sourdough's").unwrap()),
            vec!["S", "AW1", "ER0", "D", "OW2", "Z"]
        );
    }

    #[test]
    fn test_stress_extraction_and_packing() {
        for spk in 0..42u32 {
            for stress in 0..=2u8 {
                let ps = PhoneStress::new(spk, stress);
                assert_eq!(ps.spk_id(), spk);
                assert_eq!(ps.stress(), stress);
                assert_eq!(ps.symbol(), spk_id_to_arpabet(spk));
            }
        }
        assert_eq!(std::mem::size_of::<PhoneStress>(), 1);
    }

    #[test]
    fn test_gunzip_rejects_corrupt_streams_without_panic() {
        assert!(gunzip(&[]).is_err());
        assert!(gunzip(&[0x1F, 0x8B]).is_err());
        assert!(gunzip(b"not a gzip stream at all").is_err());
        // Bad compression method
        let mut bad_method = vec![0u8; 20];
        bad_method[0] = 0x1F;
        bad_method[1] = 0x8B;
        bad_method[2] = 9;
        assert!(gunzip(&bad_method).is_err());
        // Reserved flags set
        let mut bad_flags = vec![0u8; 20];
        bad_flags[0] = 0x1F;
        bad_flags[1] = 0x8B;
        bad_flags[2] = 8;
        bad_flags[3] = 0xE0;
        assert!(gunzip(&bad_flags).is_err());
        // Reserved DEFLATE block type 3
        let mut bad_btype = vec![0u8; 20];
        bad_btype[0] = 0x1F;
        bad_btype[1] = 0x8B;
        bad_btype[2] = 8;
        bad_btype[10] = 0x07; // bfinal=1, btype=3
        assert!(gunzip(&bad_btype).is_err());
        // Real gzip with flipped byte in CRC trailer
        let path = find_default_dict_path().expect("expected cmudict.dict.gz");
        let mut real = fs::read(path).expect("read cmudict.dict.gz");
        let last = real.len() - 1;
        real[last] ^= 0xFF;
        assert!(gunzip(&real).is_err());
        // Real gzip truncated mid-stream
        assert!(gunzip(&real[..real.len() / 2]).is_err());
        // Valid stored block (btype=0) wrapped in gzip: "hi"
        let payload = b"hi";
        let crc = crc32_ieee(payload);
        let mut stored_gz = vec![0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 0];
        stored_gz.push(0x01); // bfinal=1, btype=0
        let len = payload.len() as u16;
        stored_gz.extend_from_slice(&len.to_le_bytes());
        stored_gz.extend_from_slice(&(!len).to_le_bytes());
        stored_gz.extend_from_slice(payload);
        stored_gz.extend_from_slice(&crc.to_le_bytes());
        stored_gz.extend_from_slice(&(len as u32).to_le_bytes());
        assert_eq!(gunzip(&stored_gz).unwrap(), b"hi");
    }

    #[test]
    fn test_global_lookup_works() {
        let p = lookup_global("police").expect("global lookup for 'police' failed");
        assert_eq!(fmt_phones(&p), vec!["P", "AH0", "L", "IY1", "S"]);
    }

    #[test]
    fn test_parity_50_tricky_npc_words_against_talk_lexicon() {
        let dict = load_repo_dict();
        let expected: [(&str, &[&str]); 50] = [
            ("police", &["P", "AH0", "L", "IY1", "S"]),
            ("knife", &["N", "AY1", "F"]),
            ("knight", &["N", "AY1", "T"]),
            ("through", &["TH", "R", "UW1"]),
            ("thought", &["TH", "AO1", "T"]),
            ("listen", &["L", "IH1", "S", "AH0", "N"]),
            ("castle", &["K", "AE1", "S", "AH0", "L"]),
            ("colonel", &["K", "ER1", "N", "AH0", "L"]),
            ("wednesday", &["W", "EH1", "N", "Z", "D", "IY0"]),
            ("island", &["AY1", "L", "AH0", "N", "D"]),
            ("sourdough", &["S", "AW1", "ER0", "D", "OW2"]),
            ("plough", &["P", "L", "AW1"]),
            ("receipt", &["R", "IH0", "S", "IY1", "T"]),
            ("debt", &["D", "EH1", "T"]),
            ("subtle", &["S", "AH1", "T", "AH0", "L"]),
            ("gnat", &["N", "AE1", "T"]),
            ("gnome", &["N", "OW1", "M"]),
            ("psalm", &["S", "AA1", "L", "M"]),
            ("pneumonia", &["N", "UW0", "M", "OW1", "N", "Y", "AH0"]),
            ("yacht", &["Y", "AA1", "T"]),
            ("chaos", &["K", "EY1", "AA0", "S"]),
            ("choir", &["K", "W", "AY1", "ER0"]),
            ("aisle", &["AY1", "L"]),
            ("ballet", &["B", "AE0", "L", "EY1"]),
            ("bouquet", &["B", "UW0", "K", "EY1"]),
            ("bureau", &["B", "Y", "UH1", "R", "OW0"]),
            ("debris", &["D", "AH0", "B", "R", "IY1"]),
            ("epitome", &["IH0", "P", "IH1", "T", "AH0", "M", "IY0"]),
            ("facade", &["F", "AH0", "S", "AA1", "D"]),
            ("gauge", &["G", "EY1", "JH"]),
            ("heir", &["EH1", "R"]),
            ("honest", &["AA1", "N", "AH0", "S", "T"]),
            ("hour", &["AW1", "ER0"]),
            ("knuckle", &["N", "AH1", "K", "AH0", "L"]),
            ("mortgage", &["M", "AO1", "R", "G", "AH0", "JH"]),
            ("muscle", &["M", "AH1", "S", "AH0", "L"]),
            ("niche", &["N", "IH1", "CH"]),
            ("pharaoh", &["F", "EH1", "R", "OW0"]),
            ("plumber", &["P", "L", "AH1", "M", "ER0"]),
            ("rendezvous", &["R", "AA1", "N", "D", "IH0", "V", "UW2"]),
            ("salmon", &["S", "AE1", "M", "AH0", "N"]),
            ("sword", &["S", "AO1", "R", "D"]),
            ("thorough", &["TH", "ER1", "OW0"]),
            ("tongue", &["T", "AH1", "NG"]),
            ("corps", &["K", "AO1", "R"]),
            ("indict", &["IH2", "N", "D", "AY1", "T"]),
            ("mnemonic", &["N", "IH0", "M", "AA1", "N", "IH0", "K"]),
            ("watchknight", &["W", "AA1", "CH", "N", "AY2", "T"]),
            ("sourdough's", &["S", "AW1", "ER0", "D", "OW2", "Z"]),
            ("swordsmiths", &["S", "AO1", "R", "D", "S", "M", "IH2", "TH", "S"]),
        ];
        let mut matched = 0usize;
        for (word, want) in expected {
            let got = dict
                .lookup(word)
                .unwrap_or_else(|| panic!("missing word '{word}'"));
            let got_strs = fmt_phones(&got);
            let want_strs: Vec<String> = want.iter().map(|s| (*s).to_string()).collect();
            assert_eq!(got_strs, want_strs, "parity mismatch for '{word}'");
            matched += 1;
        }
        eprintln!("cmudict: talk_lexicon.py parity = {matched}/{}", expected.len());
    }

    #[test]
    fn test_non_ascii_utf8_safety_no_panic() {
        let dict = CmuDict::from_str("run R AH1 N\nstop S T AA1 P\ntry T R AY1\n").unwrap();
        // Public lookup path (also guards multi-byte apostrophe stripping and compound splits).
        for word in ["人ing", "人es", "人s", "cafés", "ααing", "αααα", "日本語"] {
            assert_eq!(dict.lookup(word), None, "expected None for '{word}'");
        }
        // Direct stem helper calls bypass lookup_inner's ASCII early return.
        assert_eq!(dict.find_s_stem("人e"), None);
        assert_eq!(dict.find_s_stem("cafée"), None);
        assert_eq!(dict.find_inflection_stem("人"), None);
        assert_eq!(dict.find_inflection_stem("αα"), None);
        // Existing ASCII inflections keep working.
        assert_eq!(
            fmt_phones(&dict.lookup("running").unwrap()),
            vec!["R", "AH1", "N", "IH0", "NG"]
        );
        assert_eq!(
            fmt_phones(&dict.lookup("stopped").unwrap()),
            vec!["S", "T", "AA1", "P", "T"]
        );
        assert_eq!(
            fmt_phones(&dict.lookup("tries").unwrap()),
            vec!["T", "R", "AY1", "Z"]
        );
    }
}
