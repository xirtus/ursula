//! Pure-Rust, zero-dependency, zero-`unsafe` CMU Pronouncing Dictionary loader
//! reusing the single embedded BSD-2-Clause dictionary and RFC 1952 gzip / DEFLATE
//! decompressor owned by [`crate::g2p`] (`CMUDICT_GZ` + `inflate_gzip_rfc1952`).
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

use crate::g2p::{inflate_gzip_rfc1952, CMUDICT_GZ, CMUDICT_MAX_UNCOMPRESSED_BYTES};
use crate::speak::{arpabet_symbol_to_spk_id, spk_id_to_arpabet};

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

/// Decompress a single-member RFC 1952 gzip stream via [`crate::g2p::inflate_gzip_rfc1952`].
pub fn gunzip(input: &[u8]) -> Result<Vec<u8>, String> {
    inflate_gzip_rfc1952(input, CMUDICT_MAX_UNCOMPRESSED_BYTES)
}

impl CmuDict {
    /// Load and parse a CMUdict file from `path` (auto-detects gzip magic `1F 8B` vs plain text).
    pub fn load_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let raw = fs::read(p)
            .map_err(|e| format!("failed to read CMUdict '{}': {e}", p.display()))?;
        Self::from_bytes(&raw)
            .map_err(|e| format!("failed to parse CMUdict '{}': {e}", p.display()))
    }

    /// Load the default CMUdict: honors an explicit `URSULA_CMUDICT` file override when set,
    /// otherwise inflates the single embedded [`crate::g2p::CMUDICT_GZ`] dictionary offline.
    pub fn load_default() -> Result<Self, String> {
        if let Ok(env_path) = std::env::var("URSULA_CMUDICT") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_file() {
                    return Self::load_path(p);
                }
            }
        }
        Self::from_bytes(CMUDICT_GZ)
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

    /// Parse plain-text CMUdict contents (`cmudict.dict` or classic `cmudict`), skipping `#` and
    /// `;;;` comments and keeping the primary pronunciation when `(2)`/`(3)` variants appear.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(text: &str) -> Result<Self, String> {
        let mut entries: HashMap<String, Vec<PhoneStress>> = HashMap::with_capacity(131_072);
        for line in text.lines() {
            let trimmed = line.trim_start();
            if trimmed.is_empty() || trimmed.starts_with(";;;") || trimmed.starts_with('#') {
                continue;
            }
            let body = match trimmed.split_once('#') {
                Some((head, _)) => head,
                None => trimmed,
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

/// Return the lazily initialized process-global default [`CmuDict`].
pub fn global() -> Option<&'static CmuDict> {
    DEFAULT_DICT
        .get_or_init(|| CmuDict::load_default().ok())
        .as_ref()
}

/// Look up a word in the lazily cached global [`CmuDict`].
pub fn lookup_global(word: &str) -> Option<Vec<PhoneStress>> {
    global()?.lookup(word)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(phones: &[PhoneStress]) -> Vec<String> {
        phones
            .iter()
            .map(|p| {
                let sym = p.symbol().to_ascii_uppercase();
                if matches!(
                    sym.as_str(),
                    "AA" | "AE"
                        | "AH"
                        | "AO"
                        | "AW"
                        | "AY"
                        | "EH"
                        | "ER"
                        | "EY"
                        | "IH"
                        | "IY"
                        | "OW"
                        | "OY"
                        | "UH"
                        | "UW"
                ) {
                    format!("{sym}{}", p.stress())
                } else {
                    sym
                }
            })
            .collect()
    }

    #[test]
    fn embedded_cmudict_preserves_stress_and_matches_irregular_words() {
        let dict = CmuDict::load_default().expect("embedded cmudict.gz loads offline");
        assert!(dict.len() > 100_000, "unexpected dict size {}", dict.len());

        let police = fmt(&dict.lookup("police").expect("police"));
        assert_eq!(police, vec!["P", "AH0", "L", "IY1", "S"]);

        let knife = fmt(&dict.lookup("knife").expect("knife"));
        assert_eq!(knife, vec!["N", "AY1", "F"]);

        let through = fmt(&dict.lookup("through").expect("through"));
        assert_eq!(through, vec!["TH", "R", "UW1"]);

        let thought = fmt(&dict.lookup("thought").expect("thought"));
        assert_eq!(thought, vec!["TH", "AO1", "T"]);

        let listen = fmt(&dict.lookup("listen").expect("listen"));
        assert_eq!(listen, vec!["L", "IH1", "S", "AH0", "N"]);

        let castle = fmt(&dict.lookup("castle").expect("castle"));
        assert_eq!(castle, vec!["K", "AE1", "S", "AH0", "L"]);

        // Compound split demotes primary stress on right side to secondary.
        let synthetic = CmuDict::from_str(
            ";;; comment header\n\
             cat K AE1 T\n\
             cat(2) K AA1 T\n\
             dog D AO1 G\n",
        )
        .expect("parse synthetic");
        assert_eq!(synthetic.len(), 2);
        assert_eq!(fmt(&synthetic.lookup("cat").unwrap()), vec!["K", "AE1", "T"]);
        assert_eq!(
            fmt(&synthetic.lookup("catdog").unwrap()),
            vec!["K", "AE1", "T", "D", "AO2", "G"]
        );
        assert_eq!(
            fmt(&synthetic.lookup("cats").unwrap()),
            vec!["K", "AE1", "T", "S"]
        );
        assert_eq!(
            fmt(&synthetic.lookup("dog's").unwrap()),
            vec!["D", "AO1", "G", "Z"]
        );
    }

    #[test]
    fn phone_stress_roundtrips_compact_byte() {
        for id in 0..39u32 {
            for stress in 0..=2u8 {
                let ps = PhoneStress::new(id, stress);
                assert_eq!(ps.spk_id(), id);
                assert_eq!(ps.stress(), stress);
            }
        }
    }
}
