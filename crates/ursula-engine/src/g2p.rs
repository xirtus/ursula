//! Full 42-phoneme English Grapheme-to-Phoneme (G2P) front-end with:
//! - Exact 42-phoneme inventory matching VOXFLOW1
//! - Rich singing/lyric English lexicon covering sibilants, affricates, dentals,
//!   stops, nasals, liquids, glides, and all vowels/diphthongs
//! - Embedded BSD-2-Clause CMU Pronouncing Dictionary (`studio/anatomy/vendor/cmudict.gz`,
//!   126k words) with inflectional suffixes and compound splits matching `python/talk_lexicon.py`
//! - Comprehensive letter-to-sound rule fallback for out-of-vocabulary words
//! - Automatic unstressed function-word schwa (`ax`) reduction (`to, the, and, for, of, in, a`, ...)
//! - Automatic phrase-initial breath (`br`) insertion
//! - Optional `.osing` override dictionaries (`g2p/en.json`, `g2p/ja.json`, `g2p/sv.json`)
//! - Japanese kana G2P (hiragana/katakana, digraphs, geminate `っ`, `ー` prolongation, kanji warnings)
//! - Swedish `SWEDISH_WORD_MAP` lexicon + grapheme rules
//! - OpenSing ARPAbet / `ja_*` -> Ursula 42-phoneme ID bridge

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

/// Embedded raw CMU Pronouncing Dictionary (`BSD-2-Clause`, see `studio/anatomy/vendor/CMU-LICENSE`).
pub(crate) const CMUDICT_GZ: &[u8] = include_bytes!("../../../studio/anatomy/vendor/cmudict.gz");
pub(crate) const CMUDICT_MAX_UNCOMPRESSED_BYTES: usize = 16 * 1024 * 1024;

/// Exact 42-phoneme table matching VOXFLOW1 (`n_phonemes = 42`).
pub const PHONEMES: [&str; 42] = [
    "sil", "br", "aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy",
    "uh", "uw", "ax", "b", "ch", "d", "dh", "f", "g", "hh", "jh", "k", "l", "m", "n", "ng", "p",
    "r", "s", "sh", "t", "th", "v", "w", "y", "z", "zh",
];

pub const PH_SIL: usize = 0;
pub const PH_BR: usize = 1;

/// Map a phoneme symbol (case-insensitive, optional ARPAbet stress digits stripped) to its 0..41 ID.
pub fn phoneme_to_id(ph: &str) -> Option<usize> {
    let trimmed = ph.trim().trim_end_matches(|c: char| c.is_ascii_digit());
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "" | "pau" | "sp" | "sil" => Some(PH_SIL),
        "br" | "breath" => Some(PH_BR),
        "h" => Some(24), // hh
        other => PHONEMES.iter().position(|&p| p == other),
    }
}

/// Convert a phoneme ID (0..41) back to its canonical symbol.
#[inline]
pub fn id_to_phoneme(id: usize) -> &'static str {
    PHONEMES.get(id).copied().unwrap_or("sil")
}

/// Returns true if phoneme ID is a vowel or diphthong (`aa`..`ax`, indices 2..=17).
#[inline]
pub fn is_vowel_id(id: usize) -> bool {
    (2..=17).contains(&id)
}

/// Returns true if phoneme ID is unvoiced (`sil, br, ch, f, hh, k, p, s, sh, t, th`).
#[inline]
pub fn is_unvoiced_id(id: usize) -> bool {
    matches!(
        id,
        0  // sil
        | 1  // br
        | 19 // ch
        | 22 // f
        | 24 // hh
        | 26 // k
        | 31 // p
        | 33 // s
        | 34 // sh
        | 35 // t
        | 36 // th
    )
}

/// Returns true if phoneme ID is voiced (vowels and voiced consonants).
#[inline]
pub fn is_voiced_id(id: usize) -> bool {
    id < PHONEMES.len() && !is_unvoiced_id(id)
}

/// Returns true if phoneme ID is a silence or breath token.
#[inline]
pub fn is_pause_id(id: usize) -> bool {
    id == PH_SIL || id == PH_BR
}

/// Returns true if the lowercase word is an unstressed English function word
/// whose vowel reduces to schwa (`ax`).
pub fn is_reduced_function_word(word_lower: &str) -> bool {
    matches!(
        word_lower,
        "a" | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "but"
            | "can"
            | "for"
            | "from"
            | "had"
            | "has"
            | "have"
            | "in"
            | "of"
            | "or"
            | "than"
            | "that"
            | "the"
            | "to"
            | "was"
            | "were"
    )
}

/// Default prior duration in seconds for a phoneme before Duration Net scaling.
pub fn default_phoneme_duration_s(id: usize) -> f32 {
    match id {
        0 => 0.12,            // sil
        1 => 0.14,            // br
        2..=16 => 0.20,       // full vowels / diphthongs
        17 => 0.08,           // ax (reduced schwa)
        33 | 34 => 0.12,      // s, sh
        40 | 41 => 0.095,     // z, zh
        19 | 25 => 0.10,      // ch, jh
        22 | 36 | 24 => 0.09, // f, th, hh
        37 | 21 => 0.07,      // v, dh
        31 | 35 | 26 => 0.07, // p, t, k
        18 | 20 | 23 => 0.055,// b, d, g
        28 | 29 | 30 => 0.08, // m, n, ng
        27 | 32 | 38 | 39 => 0.075, // l, r, w, y
        _ => 0.08,
    }
}

#[derive(Clone, Copy)]
struct CmuEntry {
    key_off: u32,
    key_len: u16,
    ph_off: u32,
    ph_len: u16,
}

/// Compact, zero-dependency CMU Pronouncing Dictionary store (12 bytes/entry index,
/// packed phoneme IDs mapped back to canonical `&'static str` entries in `PHONEMES`).
pub struct CmuDict {
    keys: String,
    phones: Vec<u8>,
    entries: Vec<CmuEntry>,
}

fn strip_variant_suffix(token: &str) -> &str {
    if let Some(rest) = token.strip_suffix(')') {
        if let Some(open) = rest.rfind('(') {
            let digits = &rest[open + 1..];
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                return &rest[..open];
            }
        }
    }
    token
}

pub(crate) fn inflate_gzip_rfc1952(gz: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if gz.len() < 18 || gz[0] != 0x1f || gz[1] != 0x8b || gz[2] != 8 {
        return Err("invalid gzip header".to_string());
    }
    let flg = gz[3];
    if flg & 0xe0 != 0 {
        return Err("unsupported gzip header flags".to_string());
    }
    let mut pos = 10usize;
    let body_end = gz.len() - 8;
    if flg & 0x04 != 0 {
        if pos + 2 > body_end {
            return Err("truncated gzip FEXTRA length".to_string());
        }
        let xlen = u16::from_le_bytes([gz[pos], gz[pos + 1]]) as usize;
        pos = pos
            .checked_add(2 + xlen)
            .filter(|&p| p <= body_end)
            .ok_or_else(|| "truncated gzip FEXTRA payload".to_string())?;
    }
    if flg & 0x08 != 0 {
        let nul = gz[pos..body_end]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "unterminated gzip FNAME".to_string())?;
        pos += nul + 1;
    }
    if flg & 0x10 != 0 {
        let nul = gz[pos..body_end]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "unterminated gzip FCOMMENT".to_string())?;
        pos += nul + 1;
    }
    if flg & 0x02 != 0 {
        if pos + 2 > body_end {
            return Err("truncated gzip FHCRC".to_string());
        }
        let expected_hcrc = u16::from_le_bytes([gz[pos], gz[pos + 1]]);
        let actual_hcrc = (crate::osing::crc32(&gz[..pos]) & 0xffff) as u16;
        if actual_hcrc != expected_hcrc {
            return Err("gzip header CRC mismatch".to_string());
        }
        pos += 2;
    }
    if pos >= body_end {
        return Err("empty gzip deflate stream".to_string());
    }
    let out = crate::osing::inflate_rfc1951(&gz[pos..body_end], max_out)?;
    let expected_crc = u32::from_le_bytes([
        gz[body_end],
        gz[body_end + 1],
        gz[body_end + 2],
        gz[body_end + 3],
    ]);
    let actual_crc = crate::osing::crc32(&out);
    if actual_crc != expected_crc {
        return Err(format!(
            "gzip CRC32 mismatch (got {actual_crc:#010x}, expected {expected_crc:#010x})"
        ));
    }
    let expected_isize = u32::from_le_bytes([
        gz[body_end + 4],
        gz[body_end + 5],
        gz[body_end + 6],
        gz[body_end + 7],
    ]);
    if (out.len() as u32) != expected_isize {
        return Err(format!(
            "gzip ISIZE mismatch (got {}, expected {expected_isize})",
            out.len()
        ));
    }
    Ok(out)
}

fn push_s_suffix(phs: &mut Vec<&'static str>) {
    if let Some(&last) = phs.last() {
        if matches!(last, "s" | "z" | "sh" | "zh" | "ch" | "jh") {
            phs.push("ih");
            phs.push("z");
        } else if matches!(last, "p" | "t" | "k" | "f" | "th") {
            phs.push("s");
        } else {
            phs.push("z");
        }
    }
}

fn push_ed_suffix(phs: &mut Vec<&'static str>) {
    if let Some(&last) = phs.last() {
        if matches!(last, "t" | "d") {
            phs.push("ih");
            phs.push("d");
        } else if matches!(last, "p" | "k" | "f" | "th" | "s" | "sh" | "ch") {
            phs.push("t");
        } else {
            phs.push("d");
        }
    }
}

fn stem_candidates(stem: &str, is_s_suffix: bool) -> Vec<String> {
    let mut out = Vec::with_capacity(4);
    out.push(stem.to_string());
    if is_s_suffix {
        if let Some(no_e) = stem.strip_suffix('e') {
            out.push(no_e.to_string());
            if let Some(no_ie) = no_e.strip_suffix('i') {
                out.push(format!("{no_ie}y"));
            }
        }
        return out;
    }
    out.push(format!("{stem}e"));
    let bytes = stem.as_bytes();
    if bytes.len() > 2
        && bytes[bytes.len() - 1].is_ascii_alphabetic()
        && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
    {
        out.push(stem[..stem.len() - 1].to_string());
    }
    if let Some(no_i) = stem.strip_suffix('i') {
        out.push(format!("{no_i}y"));
    }
    out
}

impl CmuDict {
    /// Parse CMUdict text lines (`word PH1 PH2 ...`), handling `#` inline comments,
    /// case-insensitive words, `(2)` pronunciation variants (keeping the first entry),
    /// and ARPAbet numeric stress digits.
    pub fn from_text(text: &str) -> Self {
        let mut keys = String::with_capacity(text.len() / 3);
        let mut phones: Vec<u8> = Vec::with_capacity(text.len() / 4);
        let mut entries: Vec<CmuEntry> = Vec::with_capacity(text.len() / 24);
        let mut tmp_ids: Vec<u8> = Vec::with_capacity(16);

        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() || line.starts_with(";;;") {
                continue;
            }
            let mut parts = line.split_whitespace();
            let Some(raw_word) = parts.next() else {
                continue;
            };
            let word = strip_variant_suffix(raw_word).to_ascii_lowercase();
            if word.is_empty() {
                continue;
            }
            tmp_ids.clear();
            let mut valid = true;
            for raw_ph in parts {
                match phoneme_to_id(raw_ph) {
                    Some(id) if id < PHONEMES.len() => tmp_ids.push(id as u8),
                    _ => {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid || tmp_ids.is_empty() {
                continue;
            }
            let Ok(key_off) = u32::try_from(keys.len()) else {
                break;
            };
            let Ok(key_len) = u16::try_from(word.len()) else {
                continue;
            };
            let Ok(ph_off) = u32::try_from(phones.len()) else {
                break;
            };
            let Ok(ph_len) = u16::try_from(tmp_ids.len()) else {
                continue;
            };
            keys.push_str(&word);
            phones.extend_from_slice(&tmp_ids);
            entries.push(CmuEntry {
                key_off,
                key_len,
                ph_off,
                ph_len,
            });
        }

        // Stable sort preserves first (primary) pronunciation when `(2)`/`(3)` variants exist.
        entries.sort_by(|a, b| {
            let ka = &keys[a.key_off as usize..a.key_off as usize + a.key_len as usize];
            let kb = &keys[b.key_off as usize..b.key_off as usize + b.key_len as usize];
            ka.cmp(kb)
        });
        entries.dedup_by(|later, earlier| {
            let kl = &keys[later.key_off as usize..later.key_off as usize + later.key_len as usize];
            let ke =
                &keys[earlier.key_off as usize..earlier.key_off as usize + earlier.key_len as usize];
            kl == ke
        });
        keys.shrink_to_fit();
        phones.shrink_to_fit();
        entries.shrink_to_fit();

        Self {
            keys,
            phones,
            entries,
        }
    }

    /// Parse a gzip-compressed CMUdict file (`RFC 1952` + `osing::inflate_rfc1951`).
    pub fn from_gzip(gz: &[u8]) -> Result<Self, String> {
        let raw = inflate_gzip_rfc1952(gz, CMUDICT_MAX_UNCOMPRESSED_BYTES)?;
        let text =
            String::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in cmudict: {e}"))?;
        Ok(Self::from_text(&text))
    }

    /// Load a CMUdict file from disk (supports uncompressed text and `.gz`).
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read cmudict {}: {e}", path.display()))?;
        if bytes.starts_with(&[0x1f, 0x8b]) {
            Self::from_gzip(&bytes)
        } else {
            let text = String::from_utf8(bytes)
                .map_err(|e| format!("invalid UTF-8 in cmudict {}: {e}", path.display()))?;
            Ok(Self::from_text(&text))
        }
    }

    /// Number of unique headwords loaded.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns true if no entries are loaded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn get_exact(&self, lower_word: &str) -> Option<Vec<&'static str>> {
        let idx = self
            .entries
            .binary_search_by(|e| {
                let k = &self.keys[e.key_off as usize..e.key_off as usize + e.key_len as usize];
                k.cmp(lower_word)
            })
            .ok()?;
        let e = self.entries[idx];
        let start = e.ph_off as usize;
        let end = start + e.ph_len as usize;
        Some(
            self.phones[start..end]
                .iter()
                .map(|&id| id_to_phoneme(id as usize))
                .collect(),
        )
    }

    /// Direct case-insensitive lookup returning canonical stress-stripped 42-phoneme symbols.
    pub fn lookup(&self, word: &str) -> Option<Vec<&'static str>> {
        let lower = word.to_ascii_lowercase();
        self.get_exact(&lower)
    }

    /// Lookup matching `python/talk_lexicon.py` precedence:
    /// exact word -> `'s` possessive -> apostrophe-stripped -> `-s/-ed/-ing/-er/-ly` stem
    /// restoration -> two-word compound split.
    pub fn lookup_with_inflections(&self, raw_word: &str) -> Option<Vec<&'static str>> {
        let normalized: String = raw_word
            .chars()
            .map(|c| match c {
                '\u{2019}' | '\u{2018}' => '\'',
                other => other.to_ascii_lowercase(),
            })
            .collect();
        if normalized.is_empty() {
            return None;
        }
        if let Some(phs) = self.get_exact(&normalized) {
            return Some(phs);
        }
        let trimmed = normalized.trim_matches('\'');
        if trimmed.is_empty() {
            return None;
        }
        if trimmed != normalized {
            if let Some(phs) = self.get_exact(trimmed) {
                return Some(phs);
            }
        }
        if let Some(stem) = trimmed.strip_suffix("'s") {
            if let Some(mut phs) = self.lookup_with_inflections(stem) {
                push_s_suffix(&mut phs);
                return Some(phs);
            }
        }
        let w: String = trimmed.chars().filter(|&c| c != '\'').collect();
        if w.is_empty() {
            return None;
        }
        if let Some(phs) = self.get_exact(&w) {
            return Some(phs);
        }

        // Regular inflectional endings (matching `python/talk_lexicon.py`).
        for &(end, kind) in &[
            ("s", 0u8),
            ("ed", 1u8),
            ("ing", 2u8),
            ("er", 3u8),
            ("ly", 4u8),
        ] {
            if let Some(stem) = w.strip_suffix(end) {
                if stem.len() >= 3 {
                    for cand in stem_candidates(stem, kind == 0) {
                        if let Some(mut phs) = self.get_exact(&cand) {
                            match kind {
                                0 => push_s_suffix(&mut phs),
                                1 => push_ed_suffix(&mut phs),
                                2 => {
                                    phs.push("ih");
                                    phs.push("ng");
                                }
                                3 => phs.push("er"),
                                4 => {
                                    if phs.last() == Some(&"l") {
                                        phs.pop();
                                    }
                                    phs.push("l");
                                    phs.push("iy");
                                }
                                _ => {}
                            }
                            return Some(phs);
                        }
                    }
                }
            }
        }

        // Two-word compound split (both halves length >= 3).
        if w.len() >= 6 && w.is_ascii() {
            for cut in (3..=w.len() - 3).rev() {
                if let (Some(mut a), Some(b)) =
                    (self.get_exact(&w[..cut]), self.get_exact(&w[cut..]))
                {
                    a.extend(b);
                    return Some(a);
                }
            }
        }

        None
    }
}

/// Process-wide lazily inflated embedded BSD-2-Clause CMUdict (`studio/anatomy/vendor/cmudict.gz`).
pub fn cmudict() -> &'static CmuDict {
    static DICT: OnceLock<CmuDict> = OnceLock::new();
    DICT.get_or_init(|| {
        CmuDict::from_gzip(CMUDICT_GZ).expect("embedded studio/anatomy/vendor/cmudict.gz invalid")
    })
}

/// Look up a word in the embedded BSD-2-Clause CMUdict (with inflection/compound fallback).
pub fn lookup_cmudict(word: &str) -> Option<Vec<&'static str>> {
    cmudict().lookup_with_inflections(word)
}

/// Convert a single English word (case-insensitive, punctuation ignored) into a sequence
/// of canonical 42-phoneme symbols. Automatically applies unstressed function-word schwa
/// (`ax`) reduction for words like `to, the, and, for, of, in, a`, then falls back to the
/// embedded BSD-2-Clause CMUdict (~126k words), inflectional/compound resolution, and
/// finally letter-to-sound rules for true OOV words.
pub fn word_to_phonemes(raw_word: &str) -> Vec<&'static str> {
    let cleaned: String = raw_word
        .chars()
        .map(|c| match c {
            '\u{2019}' | '\u{2018}' => '\'',
            other => other,
        })
        .filter(|c| c.is_ascii_alphabetic() || *c == '\'')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if cleaned.is_empty() {
        return Vec::new();
    }

    if let Some(phs) = lookup_lexicon(&cleaned) {
        return phs.to_vec();
    }
    let trimmed = cleaned.trim_matches('\'');
    if trimmed != cleaned && !trimmed.is_empty() {
        if let Some(phs) = lookup_lexicon(trimmed) {
            return phs.to_vec();
        }
    }

    // Embedded BSD-2-Clause CMUdict (exact word, apostrophe handling, inflections, compounds).
    if let Some(phs) = cmudict().lookup_with_inflections(&cleaned) {
        return phs;
    }

    // Handle contractions / possessive `'s` for stems outside CMUdict.
    if let Some(stem) = trimmed.strip_suffix("'s") {
        if !stem.is_empty() {
            let mut phs = word_to_phonemes(stem);
            push_s_suffix(&mut phs);
            return phs;
        }
    }

    // Fallback letter-to-sound rules (strip apostrophes for rule matching).
    let alpha: String = trimmed.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    if alpha.is_empty() {
        return Vec::new();
    }
    if let Some(phs) = lookup_lexicon(&alpha) {
        return phs.to_vec();
    }
    rule_based_g2p(&alpha)
}

/// Convert a full lyrics phrase into a phoneme sequence with phrase-initial breath (`br`),
/// mid-phrase breath/pause handling on punctuation (`,`, `;`, `.`, `!`, `?`, `/`),
/// and automatic function-word schwa (`ax`) reduction.
pub fn lyrics_to_phonemes(lyrics: &str) -> Vec<&'static str> {
    let mut out = Vec::new();
    let trimmed = lyrics.trim();
    if trimmed.is_empty() {
        return vec!["sil"];
    }

    // Phrase-initial studio breath
    out.push("br");

    for token in trimmed.split_whitespace() {
        // Check trailing phrase break punctuation
        let has_break = token.ends_with(',')
            || token.ends_with(';')
            || token.ends_with('.')
            || token.ends_with('!')
            || token.ends_with('?')
            || token == "/";

        let mut phs = word_to_phonemes(token);
        out.append(&mut phs);

        if has_break {
            out.push("br");
        }
    }

    // Remove trailing redundant breath right at the end of utterance
    while out.len() > 1 && out.last() == Some(&"br") {
        out.pop();
    }
    out
}

/// Split a word's phoneme sequence into syllable-sized chunks (each centered on a vowel nucleus).
pub fn word_to_syllables(word: &str) -> Vec<Vec<&'static str>> {
    let phs = word_to_phonemes(word);
    if phs.is_empty() {
        return Vec::new();
    }

    let vowel_positions: Vec<usize> = phs
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| {
            let id = phoneme_to_id(p)?;
            if is_vowel_id(id) {
                Some(i)
            } else {
                None
            }
        })
        .collect();

    if vowel_positions.len() <= 1 {
        return vec![phs];
    }

    let mut syllables = Vec::with_capacity(vowel_positions.len());
    let mut start = 0usize;
    for w in 0..vowel_positions.len() - 1 {
        let v1 = vowel_positions[w];
        let v2 = vowel_positions[w + 1];
        let n_between = v2 - v1 - 1;
        // Maximal onset principle: keep 1 consonant with the next syllable when possible
        let split = if n_between == 0 {
            v2
        } else if n_between == 1 {
            v1 + 1
        } else {
            v2 - 1
        };
        syllables.push(phs[start..split].to_vec());
        start = split;
    }
    syllables.push(phs[start..].to_vec());
    syllables
}

/// Rich built-in English pronunciation lexicon (all outputs strictly within the 42-phoneme set).
fn lookup_lexicon(w: &str) -> Option<&'static [&'static str]> {
    let res: &'static [&'static str] = match w {
        // --- Unstressed function words with automatic schwa (`ax`) reduction ---
        "a" => &["ax"],
        "an" => &["ax", "n"],
        "and" => &["ax", "n", "d"],
        "are" => &["ax", "r"],
        "as" => &["ax", "z"],
        "at" => &["ax", "t"],
        "but" => &["b", "ax", "t"],
        "can" => &["k", "ax", "n"],
        "for" => &["f", "ax", "r"],
        "from" => &["f", "r", "ax", "m"],
        "had" => &["hh", "ax", "d"],
        "has" => &["hh", "ax", "z"],
        "have" => &["hh", "ax", "v"],
        "in" => &["ax", "n"],
        "of" => &["ax", "v"],
        "or" => &["ax", "r"],
        "than" => &["dh", "ax", "n"],
        "that" => &["dh", "ax", "t"],
        "the" => &["dh", "ax"],
        "to" => &["t", "ax"],
        "was" => &["w", "ax", "z"],
        "were" => &["w", "ax", "r"],

        // --- Pronouns, common words, contractions ---
        "i" => &["ay"],
        "i'm" => &["ay", "m"],
        "i'll" => &["ay", "l"],
        "i've" => &["ay", "v"],
        "i'd" => &["ay", "d"],
        "me" => &["m", "iy"],
        "my" => &["m", "ay"],
        "mine" => &["m", "ay", "n"],
        "you" => &["y", "uw"],
        "you're" => &["y", "uh", "r"],
        "your" => &["y", "ao", "r"],
        "we" => &["w", "iy"],
        "us" => &["ah", "s"],
        "our" => &["aw", "er"],
        "he" => &["hh", "iy"],
        "him" => &["hh", "ih", "m"],
        "his" => &["hh", "ih", "z"],
        "she" => &["sh", "iy"],
        "her" => &["hh", "er"],
        "it" => &["ih", "t"],
        "it's" => &["ih", "t", "s"],
        "its" => &["ih", "t", "s"],
        "they" => &["dh", "ey"],
        "them" => &["dh", "eh", "m"],
        "their" => &["dh", "eh", "r"],
        "this" => &["dh", "ih", "s"],
        "these" => &["dh", "iy", "z"],
        "those" => &["dh", "ow", "z"],
        "there" => &["dh", "eh", "r"],
        "here" => &["hh", "ih", "r"],
        "where" => &["w", "eh", "r"],
        "when" => &["w", "eh", "n"],
        "what" => &["w", "ah", "t"],
        "who" => &["hh", "uw"],
        "why" => &["w", "ay"],
        "how" => &["hh", "aw"],
        "with" => &["w", "ih", "dh"],
        "without" => &["w", "ih", "dh", "aw", "t"],
        "on" => &["aa", "n"],
        "off" => &["ao", "f"],
        "out" => &["aw", "t"],
        "up" => &["ah", "p"],
        "down" => &["d", "aw", "n"],
        "into" => &["ih", "n", "t", "uw"],
        "onto" => &["aa", "n", "t", "uw"],
        "over" => &["ow", "v", "er"],
        "under" => &["ah", "n", "d", "er"],
        "above" => &["ax", "b", "ah", "v"],
        "below" => &["b", "ih", "l", "ow"],
        "through" => &["th", "r", "uw"],
        "about" => &["ax", "b", "aw", "t"],
        "around" => &["ax", "r", "aw", "n", "d"],
        "across" => &["ax", "k", "r", "ao", "s"],
        "along" => &["ax", "l", "ao", "ng"],
        "away" => &["ax", "w", "ey"],
        "again" => &["ax", "g", "eh", "n"],
        "alone" => &["ax", "l", "ow", "n"],
        "alive" => &["ax", "l", "ay", "v"],
        "all" => &["ao", "l"],
        "always" => &["ao", "l", "w", "ey", "z"],
        "never" => &["n", "eh", "v", "er"],
        "ever" => &["eh", "v", "er"],
        "every" => &["eh", "v", "r", "iy"],
        "forever" => &["f", "ao", "r", "eh", "v", "er"],
        "not" => &["n", "aa", "t"],
        "no" => &["n", "ow"],
        "now" => &["n", "aw"],
        "yes" => &["y", "eh", "s"],
        "so" => &["s", "ow"],
        "do" => &["d", "uw"],
        "don't" => &["d", "ow", "n", "t"],
        "can't" => &["k", "ae", "n", "t"],
        "won't" => &["w", "ow", "n", "t"],
        "is" => &["ih", "z"],
        "be" => &["b", "iy"],
        "been" => &["b", "ih", "n"],
        "will" => &["w", "ih", "l"],
        "would" => &["w", "uh", "d"],
        "could" => &["k", "uh", "d"],
        "should" => &["sh", "uh", "d"],
        "if" => &["ih", "f"],
        "by" => &["b", "ay"],
        "my's" => &["m", "ay", "z"],
        "into's" => &["ih", "n", "t", "uw", "z"],

        // --- Sibilants (s, sh, z, zh), Affricates (ch, jh), Dentals (th, dh) ---
        "sells" => &["s", "eh", "l", "z"],
        "sea" => &["s", "iy"],
        "see" => &["s", "iy"],
        "seas" => &["s", "iy", "z"],
        "shells" => &["sh", "eh", "l", "z"],
        "shell" => &["sh", "eh", "l"],
        "shore" => &["sh", "ao", "r"],
        "shine" => &["sh", "ay", "n"],
        "shining" => &["sh", "ay", "n", "ih", "ng"],
        "shadow" => &["sh", "ae", "d", "ow"],
        "shadows" => &["sh", "ae", "d", "ow", "z"],
        "shallow" => &["sh", "ae", "l", "ow"],
        "shape" => &["sh", "ey", "p"],
        "share" => &["sh", "eh", "r"],
        "shatter" => &["sh", "ae", "t", "er"],
        "shimmer" => &["sh", "ih", "m", "er"],
        "ship" => &["sh", "ih", "p"],
        "shoe" => &["sh", "uw"],
        "shoot" => &["sh", "uw", "t"],
        "short" => &["sh", "ao", "r", "t"],
        "shout" => &["sh", "aw", "t"],
        "show" => &["sh", "ow"],
        "shut" => &["sh", "ah", "t"],
        "wish" => &["w", "ih", "sh"],
        "rush" => &["r", "ah", "sh"],
        "hush" => &["hh", "ah", "sh"],
        "wash" => &["w", "aa", "sh"],
        "ocean" => &["ow", "sh", "ax", "n"],
        "motion" => &["m", "ow", "sh", "ax", "n"],
        "emotion" => &["ih", "m", "ow", "sh", "ax", "n"],
        "measure" => &["m", "eh", "zh", "er"],
        "treasure" => &["t", "r", "eh", "zh", "er"],
        "pleasure" => &["p", "l", "eh", "zh", "er"],
        "vision" => &["v", "ih", "zh", "ax", "n"],
        "azure" => &["ae", "zh", "er"],
        "usual" => &["y", "uw", "zh", "uw", "ax", "l"],
        "mirage" => &["m", "ih", "r", "aa", "zh"],
        "rouge" => &["r", "uw", "zh"],
        "church" => &["ch", "er", "ch"],
        "change" => &["ch", "ey", "n", "jh"],
        "chance" => &["ch", "ae", "n", "s"],
        "chase" => &["ch", "ey", "s"],
        "child" => &["ch", "ay", "l", "d"],
        "check" => &["ch", "eh", "k"],
        "choose" => &["ch", "uw", "z"],
        "chill" => &["ch", "ih", "l"],
        "charm" => &["ch", "aa", "r", "m"],
        "touch" => &["t", "ah", "ch"],
        "watch" => &["w", "aa", "ch"],
        "catch" => &["k", "ae", "ch"],
        "reach" => &["r", "iy", "ch"],
        "each" => &["iy", "ch"],
        "much" => &["m", "ah", "ch"],
        "such" => &["s", "ah", "ch"],
        "future" => &["f", "y", "uw", "ch", "er"],
        "nature" => &["n", "ey", "ch", "er"],
        "picture" => &["p", "ih", "k", "ch", "er"],
        "judge" => &["jh", "ah", "jh"],
        "just" => &["jh", "ah", "s", "t"],
        "joy" => &["jh", "oy"],
        "jump" => &["jh", "ah", "m", "p"],
        "june" => &["jh", "uw", "n"],
        "journey" => &["jh", "er", "n", "iy"],
        "gentle" => &["jh", "eh", "n", "t", "ax", "l"],
        "magic" => &["m", "ae", "jh", "ih", "k"],
        "edge" => &["eh", "jh"],
        "bridge" => &["b", "r", "ih", "jh"],
        "stage" => &["s", "t", "ey", "jh"],
        "page" => &["p", "ey", "jh"],
        "angel" => &["ey", "n", "jh", "ax", "l"],
        "think" => &["th", "ih", "ng", "k"],
        "thought" => &["th", "ao", "t"],
        "thing" => &["th", "ih", "ng"],
        "things" => &["th", "ih", "ng", "z"],
        "thank" => &["th", "ae", "ng", "k"],
        "thousand" => &["th", "aw", "z", "ax", "n", "d"],
        "three" => &["th", "r", "iy"],
        "throw" => &["th", "r", "ow"],
        "thunder" => &["th", "ah", "n", "d", "er"],
        "breath" => &["b", "r", "eh", "th"],
        "breathe" => &["b", "r", "iy", "dh"],
        "beneath" => &["b", "ih", "n", "iy", "th"],
        "path" => &["p", "ae", "th"],
        "earth" => &["er", "th"],
        "north" => &["n", "ao", "r", "th"],
        "south" => &["s", "aw", "th"],
        "truth" => &["t", "r", "uw", "th"],
        "youth" => &["y", "uw", "th"],
        "faith" => &["f", "ey", "th"],
        "nothing" => &["n", "ah", "th", "ih", "ng"],
        "everything" => &["eh", "v", "r", "iy", "th", "ih", "ng"],
        "something" => &["s", "ah", "m", "th", "ih", "ng"],
        "smooth" => &["s", "m", "uw", "dh"],
        "feather" => &["f", "eh", "dh", "er"],
        "weather" => &["w", "eh", "dh", "er"],
        "together" => &["t", "ax", "g", "eh", "dh", "er"],
        "mother" => &["m", "ah", "dh", "er"],
        "father" => &["f", "aa", "dh", "er"],
        "brother" => &["b", "r", "ah", "dh", "er"],
        "other" => &["ah", "dh", "er"],
        "another" => &["ax", "n", "ah", "dh", "er"],

        // --- Core singing & lyric vocabulary ---
        "sing" => &["s", "ih", "ng"],
        "singing" => &["s", "ih", "ng", "ih", "ng"],
        "song" => &["s", "ao", "ng"],
        "songs" => &["s", "ao", "ng", "z"],
        "sound" => &["s", "aw", "n", "d"],
        "silence" => &["s", "ay", "l", "ax", "n", "s"],
        "silent" => &["s", "ay", "l", "ax", "n", "t"],
        "silver" => &["s", "ih", "l", "v", "er"],
        "sky" => &["s", "k", "ay"],
        "skies" => &["s", "k", "ay", "z"],
        "star" => &["s", "t", "aa", "r"],
        "stars" => &["s", "t", "aa", "r", "z"],
        "stay" => &["s", "t", "ey"],
        "still" => &["s", "t", "ih", "l"],
        "stone" => &["s", "t", "ow", "n"],
        "storm" => &["s", "t", "ao", "r", "m"],
        "story" => &["s", "t", "ao", "r", "iy"],
        "sun" => &["s", "ah", "n"],
        "sunlight" => &["s", "ah", "n", "l", "ay", "t"],
        "sunrise" => &["s", "ah", "n", "r", "ay", "z"],
        "sunset" => &["s", "ah", "n", "s", "eh", "t"],
        "sweet" => &["s", "w", "iy", "t"],
        "soft" => &["s", "ao", "f", "t"],
        "softly" => &["s", "ao", "f", "t", "l", "iy"],
        "slow" => &["s", "l", "ow"],
        "slowly" => &["s", "l", "ow", "l", "iy"],
        "sleep" => &["s", "l", "iy", "p"],
        "smile" => &["s", "m", "ay", "l"],
        "smoke" => &["s", "m", "ow", "k"],
        "snow" => &["s", "n", "ow"],
        "soul" => &["s", "ow", "l"],
        "summer" => &["s", "ah", "m", "er"],
        "say" => &["s", "ey"],
        "said" => &["s", "eh", "d"],
        "save" => &["s", "ey", "v"],
        "love" => &["l", "ah", "v"],
        "lovely" => &["l", "ah", "v", "l", "iy"],
        "light" => &["l", "ay", "t"],
        "lights" => &["l", "ay", "t", "s"],
        "life" => &["l", "ay", "f"],
        "live" => &["l", "ih", "v"],
        "like" => &["l", "ay", "k"],
        "line" => &["l", "ay", "n"],
        "listen" => &["l", "ih", "s", "ax", "n"],
        "little" => &["l", "ih", "t", "ax", "l"],
        "long" => &["l", "ao", "ng"],
        "look" => &["l", "uh", "k"],
        "lost" => &["l", "ao", "s", "t"],
        "low" => &["l", "ow"],
        "heart" => &["hh", "aa", "r", "t"],
        "hearts" => &["hh", "aa", "r", "t", "s"],
        "hear" => &["hh", "ih", "r"],
        "heard" => &["hh", "er", "d"],
        "heaven" => &["hh", "eh", "v", "ax", "n"],
        "hello" => &["hh", "ax", "l", "ow"],
        "high" => &["hh", "ay"],
        "hold" => &["hh", "ow", "l", "d"],
        "holding" => &["hh", "ow", "l", "d", "ih", "ng"],
        "home" => &["hh", "ow", "m"],
        "hope" => &["hh", "ow", "p"],
        "hour" => &["aw", "er"],
        "hand" => &["hh", "ae", "n", "d"],
        "hands" => &["hh", "ae", "n", "d", "z"],
        "head" => &["hh", "eh", "d"],
        "night" => &["n", "ay", "t"],
        "nights" => &["n", "ay", "t", "s"],
        "name" => &["n", "ey", "m"],
        "near" => &["n", "ih", "r"],
        "need" => &["n", "iy", "d"],
        "new" => &["n", "uw"],
        "morning" => &["m", "ao", "r", "n", "ih", "ng"],
        "moon" => &["m", "uw", "n"],
        "moonlight" => &["m", "uw", "n", "l", "ay", "t"],
        "music" => &["m", "y", "uw", "z", "ih", "k"],
        "memory" => &["m", "eh", "m", "er", "iy"],
        "memories" => &["m", "eh", "m", "er", "iy", "z"],
        "mind" => &["m", "ay", "n", "d"],
        "moment" => &["m", "ow", "m", "ax", "n", "t"],
        "mountain" => &["m", "aw", "n", "t", "ax", "n"],
        "move" => &["m", "uw", "v"],
        "make" => &["m", "ey", "k"],
        "may" => &["m", "ey"],
        "more" => &["m", "ao", "r"],
        "midnight" => &["m", "ih", "d", "n", "ay", "t"],
        "day" => &["d", "ey"],
        "days" => &["d", "ey", "z"],
        "dark" => &["d", "aa", "r", "k"],
        "darkness" => &["d", "aa", "r", "k", "n", "ax", "s"],
        "dance" => &["d", "ae", "n", "s"],
        "dawn" => &["d", "ao", "n"],
        "deep" => &["d", "iy", "p"],
        "dream" => &["d", "r", "iy", "m"],
        "dreams" => &["d", "r", "iy", "m", "z"],
        "dreaming" => &["d", "r", "iy", "m", "ih", "ng"],
        "drift" => &["d", "r", "ih", "f", "t"],
        "drifting" => &["d", "r", "ih", "f", "t", "ih", "ng"],
        "distance" => &["d", "ih", "s", "t", "ax", "n", "s"],
        "distant" => &["d", "ih", "s", "t", "ax", "n", "t"],
        "time" => &["t", "ay", "m"],
        "tonight" => &["t", "ax", "n", "ay", "t"],
        "today" => &["t", "ax", "d", "ey"],
        "tomorrow" => &["t", "ax", "m", "aa", "r", "ow"],
        "take" => &["t", "ey", "k"],
        "tell" => &["t", "eh", "l"],
        "tears" => &["t", "ih", "r", "z"],
        "true" => &["t", "r", "uw"],
        "turn" => &["t", "er", "n"],
        "twilight" => &["t", "w", "ay", "l", "ay", "t"],
        "fire" => &["f", "ay", "er"],
        "fall" => &["f", "ao", "l"],
        "falling" => &["f", "ao", "l", "ih", "ng"],
        "fade" => &["f", "ey", "d"],
        "fading" => &["f", "ey", "d", "ih", "ng"],
        "far" => &["f", "aa", "r"],
        "fast" => &["f", "ae", "s", "t"],
        "feel" => &["f", "iy", "l"],
        "feeling" => &["f", "iy", "l", "ih", "ng"],
        "find" => &["f", "ay", "n", "d"],
        "flame" => &["f", "l", "ey", "m"],
        "flower" => &["f", "l", "aw", "er"],
        "fly" => &["f", "l", "ay"],
        "flying" => &["f", "l", "ay", "ih", "ng"],
        "follow" => &["f", "aa", "l", "ow"],
        "free" => &["f", "r", "iy"],
        "friend" => &["f", "r", "eh", "n", "d"],
        "voice" => &["v", "oy", "s"],
        "voices" => &["v", "oy", "s", "ih", "z"],
        "velvet" => &["v", "eh", "l", "v", "ax", "t"],
        "valley" => &["v", "ae", "l", "iy"],
        "wind" => &["w", "ih", "n", "d"],
        "wings" => &["w", "ih", "ng", "z"],
        "winter" => &["w", "ih", "n", "t", "er"],
        "water" => &["w", "ao", "t", "er"],
        "waters" => &["w", "ao", "t", "er", "z"],
        "wave" => &["w", "ey", "v"],
        "waves" => &["w", "ey", "v", "z"],
        "way" => &["w", "ey"],
        "wait" => &["w", "ey", "t"],
        "waiting" => &["w", "ey", "t", "ih", "ng"],
        "wake" => &["w", "ey", "k"],
        "walk" => &["w", "ao", "k"],
        "warm" => &["w", "ao", "r", "m"],
        "whisper" => &["w", "ih", "s", "p", "er"],
        "whispers" => &["w", "ih", "s", "p", "er", "z"],
        "white" => &["w", "ay", "t"],
        "wild" => &["w", "ay", "l", "d"],
        "wonder" => &["w", "ah", "n", "d", "er"],
        "word" => &["w", "er", "d"],
        "words" => &["w", "er", "d", "z"],
        "world" => &["w", "er", "l", "d"],
        "rain" => &["r", "ey", "n"],
        "rainbow" => &["r", "ey", "n", "b", "ow"],
        "red" => &["r", "eh", "d"],
        "remember" => &["r", "ih", "m", "eh", "m", "b", "er"],
        "rest" => &["r", "eh", "s", "t"],
        "rhythm" => &["r", "ih", "dh", "ax", "m"],
        "ring" => &["r", "ih", "ng"],
        "rise" => &["r", "ay", "z"],
        "rising" => &["r", "ay", "z", "ih", "ng"],
        "river" => &["r", "ih", "v", "er"],
        "road" => &["r", "ow", "d"],
        "rose" => &["r", "ow", "z"],
        "run" => &["r", "ah", "n"],
        "running" => &["r", "ah", "n", "ih", "ng"],
        "blue" => &["b", "l", "uw"],
        "black" => &["b", "l", "ae", "k"],
        "bloom" => &["b", "l", "uw", "m"],
        "bright" => &["b", "r", "ay", "t"],
        "break" => &["b", "r", "ey", "k"],
        "bring" => &["b", "r", "ih", "ng"],
        "burn" => &["b", "er", "n"],
        "burning" => &["b", "er", "n", "ih", "ng"],
        "back" => &["b", "ae", "k"],
        "before" => &["b", "ih", "f", "ao", "r"],
        "begin" => &["b", "ih", "g", "ih", "n"],
        "believe" => &["b", "ih", "l", "iy", "v"],
        "beyond" => &["b", "iy", "aa", "n", "d"],
        "call" => &["k", "ao", "l"],
        "calling" => &["k", "ao", "l", "ih", "ng"],
        "calm" => &["k", "aa", "m"],
        "carry" => &["k", "ae", "r", "iy"],
        "clear" => &["k", "l", "ih", "r"],
        "close" => &["k", "l", "ow", "s"],
        "cloud" => &["k", "l", "aw", "d"],
        "clouds" => &["k", "l", "aw", "d", "z"],
        "cold" => &["k", "ow", "l", "d"],
        "color" => &["k", "ah", "l", "er"],
        "come" => &["k", "ah", "m"],
        "coming" => &["k", "ah", "m", "ih", "ng"],
        "cry" => &["k", "r", "ay"],
        "crystal" => &["k", "r", "ih", "s", "t", "ax", "l"],
        "go" => &["g", "ow"],
        "going" => &["g", "ow", "ih", "ng"],
        "gone" => &["g", "ao", "n"],
        "gold" => &["g", "ow", "l", "d"],
        "golden" => &["g", "ow", "l", "d", "ax", "n"],
        "good" => &["g", "uh", "d"],
        "goodbye" => &["g", "uh", "d", "b", "ay"],
        "glow" => &["g", "l", "ow"],
        "glowing" => &["g", "l", "ow", "ih", "ng"],
        "grace" => &["g", "r", "ey", "s"],
        "green" => &["g", "r", "iy", "n"],
        "ground" => &["g", "r", "aw", "n", "d"],
        "grow" => &["g", "r", "ow"],
        "peace" => &["p", "iy", "s"],
        "place" => &["p", "l", "ey", "s"],
        "play" => &["p", "l", "ey"],
        "promise" => &["p", "r", "aa", "m", "ax", "s"],
        "pure" => &["p", "y", "uh", "r"],
        "pulse" => &["p", "ah", "l", "s"],
        "quiet" => &["k", "w", "ay", "ax", "t"],
        "queen" => &["k", "w", "iy", "n"],
        "echo" => &["eh", "k", "ow"],
        "echoes" => &["eh", "k", "ow", "z"],
        "empty" => &["eh", "m", "p", "t", "iy"],
        "end" => &["eh", "n", "d"],
        "endless" => &["eh", "n", "d", "l", "ax", "s"],
        "evening" => &["iy", "v", "n", "ih", "ng"],
        "eye" => &["ay"],
        "eyes" => &["ay", "z"],
        "air" => &["eh", "r"],
        "open" => &["ow", "p", "ax", "n"],
        "only" => &["ow", "n", "l", "iy"],
        "one" => &["w", "ah", "n"],
        "two" => &["t", "uw"],
        "four" => &["f", "ao", "r"],
        "five" => &["f", "ay", "v"],
        "six" => &["s", "ih", "k", "s"],
        "seven" => &["s", "eh", "v", "ax", "n"],
        "eight" => &["ey", "t"],
        "nine" => &["n", "ay", "n"],
        "ten" => &["t", "eh", "n"],
        "know" => &["n", "ow"],
        "knows" => &["n", "ow", "z"],
        "keep" => &["k", "iy", "p"],
        "kiss" => &["k", "ih", "s"],
        "kind" => &["k", "ay", "n", "d"],
        "king" => &["k", "ih", "ng"],
        "laugh" => &["l", "ae", "f"],
        "leave" => &["l", "iy", "v"],
        "let" => &["l", "eh", "t"],
        "oh" => &["ow"],
        "ah" => &["aa"],
        "la" => &["l", "aa"],
        "ooh" => &["uw"],
        "yeah" => &["y", "ae"],
        "zero" => &["z", "ih", "r", "ow"],
        "zone" => &["z", "ow", "n"],
        "breeze" => &["b", "r", "iy", "z"],
        "freeze" => &["f", "r", "iy", "z"],
        "zeal" => &["z", "iy", "l"],
        _ => return None,
    };
    Some(res)
}

/// Rule-based English letter-to-sound fallback covering sibilants, affricates,
/// dentals, stops, nasals, digraphs, suffixes, and vowels/diphthongs.
fn rule_based_g2p(word: &str) -> Vec<&'static str> {
    let b = word.as_bytes();
    let n = b.len();
    let mut out: Vec<&'static str> = Vec::with_capacity(n + 2);
    let mut i = 0usize;

    let is_vowel_byte = |c: u8| matches!(c, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');

    while i < n {
        let rem = &word[i..];

        // Multi-character suffix / trigraph rules
        if rem == "tion" || rem == "sion" {
            if rem == "sion" && i > 0 && is_vowel_byte(b[i - 1]) {
                out.extend_from_slice(&["zh", "ax", "n"]);
            } else {
                out.extend_from_slice(&["sh", "ax", "n"]);
            }
            break;
        }
        if rem == "ture" {
            out.extend_from_slice(&["ch", "er"]);
            break;
        }
        if rem == "sure" {
            out.extend_from_slice(&["zh", "er"]);
            break;
        }
        if rem == "ious" || rem == "eous" {
            out.extend_from_slice(&["iy", "ax", "s"]);
            break;
        }
        if rem == "ous" {
            out.extend_from_slice(&["ax", "s"]);
            break;
        }
        if rem == "igh" || rem.starts_with("igh") {
            out.push("ay");
            i += 3;
            continue;
        }
        if rem.starts_with("tch") {
            out.push("ch");
            i += 3;
            continue;
        }
        if rem.starts_with("dge") {
            out.push("jh");
            i += 3;
            continue;
        }
        if rem == "ing" && i > 0 {
            out.extend_from_slice(&["ih", "ng"]);
            break;
        }
        if rem == "le" && i > 0 && !is_vowel_byte(b[i - 1]) {
            out.extend_from_slice(&["ax", "l"]);
            break;
        }

        // Silent final 'e' (when preceded by consonant and word already has a vowel)
        if i + 1 == n && b[i] == b'e' && n > 2 && !out.is_empty() {
            let has_vowel = out
                .iter()
                .any(|&p| phoneme_to_id(p).map(is_vowel_id).unwrap_or(false));
            if has_vowel {
                i += 1;
                continue;
            }
        }

        // Digraphs
        if i + 1 < n {
            let pair = &word[i..i + 2];
            match pair {
                "sh" => {
                    out.push("sh");
                    i += 2;
                    continue;
                }
                "ch" => {
                    out.push("ch");
                    i += 2;
                    continue;
                }
                "th" => {
                    // Voiced `dh` in word-final `the` or intervocalic `ther`
                    if rem == "the" || rem.starts_with("ther") {
                        out.push("dh");
                    } else {
                        out.push("th");
                    }
                    i += 2;
                    continue;
                }
                "ng" => {
                    out.push("ng");
                    i += 2;
                    continue;
                }
                "nk" => {
                    out.extend_from_slice(&["ng", "k"]);
                    i += 2;
                    continue;
                }
                "ph" => {
                    out.push("f");
                    i += 2;
                    continue;
                }
                "wh" => {
                    out.push("w");
                    i += 2;
                    continue;
                }
                "ck" => {
                    out.push("k");
                    i += 2;
                    continue;
                }
                "qu" => {
                    out.extend_from_slice(&["k", "w"]);
                    i += 2;
                    continue;
                }
                "kn" if i == 0 => {
                    out.push("n");
                    i += 2;
                    continue;
                }
                "wr" if i == 0 => {
                    out.push("r");
                    i += 2;
                    continue;
                }
                "gh" => {
                    if i == 0 {
                        out.push("g");
                    }
                    i += 2;
                    continue;
                }
                "ee" | "ea" => {
                    out.push("iy");
                    i += 2;
                    continue;
                }
                "oo" => {
                    out.push("uw");
                    i += 2;
                    continue;
                }
                "ai" | "ay" => {
                    out.push("ey");
                    i += 2;
                    continue;
                }
                "oa" => {
                    out.push("ow");
                    i += 2;
                    continue;
                }
                "ow" => {
                    if i + 2 == n {
                        out.push("ow");
                    } else {
                        out.push("aw");
                    }
                    i += 2;
                    continue;
                }
                "ou" => {
                    out.push("aw");
                    i += 2;
                    continue;
                }
                "oi" | "oy" => {
                    out.push("oy");
                    i += 2;
                    continue;
                }
                "au" | "aw" => {
                    out.push("ao");
                    i += 2;
                    continue;
                }
                "ie" | "ei" => {
                    out.push("iy");
                    i += 2;
                    continue;
                }
                "eu" | "ew" => {
                    out.push("uw");
                    i += 2;
                    continue;
                }
                "ar" => {
                    out.extend_from_slice(&["aa", "r"]);
                    i += 2;
                    continue;
                }
                "er" | "ir" | "ur" => {
                    out.push("er");
                    i += 2;
                    continue;
                }
                "or" => {
                    out.extend_from_slice(&["ao", "r"]);
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }

        // Collapse double consonants (e.g., ll, ss, tt, mm)
        if i + 1 < n && b[i] == b[i + 1] && !is_vowel_byte(b[i]) {
            i += 1;
            continue;
        }

        // Magic-e check: vowel + single consonant + final 'e'
        let magic_e = i + 2 == n - 1
            && b[n - 1] == b'e'
            && is_vowel_byte(b[i])
            && !is_vowel_byte(b[i + 1]);

        match b[i] {
            b'a' => out.push(if magic_e { "ey" } else { "ae" }),
            b'e' => out.push(if magic_e || i + 1 == n { "iy" } else { "eh" }),
            b'i' => out.push(if magic_e { "ay" } else { "ih" }),
            b'o' => out.push(if magic_e || i + 1 == n { "ow" } else { "aa" }),
            b'u' => out.push(if magic_e { "uw" } else { "ah" }),
            b'y' => {
                if i == 0 {
                    out.push("y");
                } else if n <= 3 {
                    out.push("ay");
                } else {
                    out.push("iy");
                }
            }
            b'b' => out.push("b"),
            b'c' => {
                if i + 1 < n && matches!(b[i + 1], b'e' | b'i' | b'y') {
                    out.push("s");
                } else {
                    out.push("k");
                }
            }
            b'd' => out.push("d"),
            b'f' => out.push("f"),
            b'g' => {
                if i + 1 < n && matches!(b[i + 1], b'e' | b'i' | b'y') {
                    out.push("jh");
                } else {
                    out.push("g");
                }
            }
            b'h' => out.push("hh"),
            b'j' => out.push("jh"),
            b'k' => out.push("k"),
            b'l' => out.push("l"),
            b'm' => out.push("m"),
            b'n' => out.push("n"),
            b'p' => out.push("p"),
            b'q' => out.push("k"),
            b'r' => out.push("r"),
            b's' => {
                // Final 's' after a voiced sound becomes 'z'
                if i + 1 == n
                    && out
                        .last()
                        .and_then(|&p| phoneme_to_id(p))
                        .map(is_voiced_id)
                        .unwrap_or(false)
                {
                    out.push("z");
                } else {
                    out.push("s");
                }
            }
            b't' => out.push("t"),
            b'v' => out.push("v"),
            b'w' => out.push("w"),
            b'x' => out.extend_from_slice(&["k", "s"]),
            b'z' => out.push("z"),
            _ => {}
        }
        i += 1;
    }

    if out.is_empty() {
        out.push("ax");
    }
    out
}

// =============================================================================
// Multilingual G2P (OpenSing v0.2.0 MIT-ported JA kana, internal SV map,
// override dictionaries, explicit phoneme overrides, and 42-phoneme bridge)
// =============================================================================

/// Result of multilingual lyric-to-phoneme conversion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct G2pResult {
    pub phonemes: Vec<String>,
    pub warnings: Vec<String>,
    /// True if a Japanese geminate marker (`っ`/`ッ`/`cl`/`ja_cl`) was encountered.
    pub geminate_hold: bool,
    /// True if the lyric is a continuation token (`-`, `+`, `—`, `ー`) with no explicit override.
    pub is_continuation: bool,
}

/// Optional per-language override dictionaries loaded from `g2p/{en,ja,sv}.json`.
/// Entries ALWAYS take precedence over built-in lexicons and grapheme rules.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct G2pOverrides {
    pub en: BTreeMap<String, Vec<String>>,
    pub ja: BTreeMap<String, Vec<String>>,
    pub sv: BTreeMap<String, Vec<String>>,
}

impl G2pOverrides {
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse a single language override JSON object (`{"word": ["P1", "P2"]}`).
    pub fn from_json_str(lang: &str, json: &str) -> Result<Self, String> {
        let mut overrides = Self::new();
        overrides.load_lang_json(lang, json)?;
        Ok(overrides)
    }

    /// Merge entries from a JSON string (`{"word": ["P1", "P2"]}`) into the given language map.
    pub fn load_lang_json(&mut self, lang: &str, json: &str) -> Result<usize, String> {
        let map = parse_override_json(json)?;
        let count = map.len();
        for (k, v) in map {
            self.insert(lang, k, v);
        }
        Ok(count)
    }

    /// Load `en.json`, `ja.json`, and `sv.json` from a `g2p/` directory if present.
    pub fn load_from_dir(dir: &Path) -> Result<Self, String> {
        let mut overrides = Self::new();
        for (lang, file) in [("en", "en.json"), ("ja", "ja.json"), ("sv", "sv.json")] {
            let path = dir.join(file);
            if path.is_file() {
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
                overrides
                    .load_lang_json(lang, &text)
                    .map_err(|e| format!("invalid {}: {}", path.display(), e))?;
            }
        }
        Ok(overrides)
    }

    /// Insert an override entry using language-appropriate key normalization.
    pub fn insert(&mut self, lang: &str, key: impl Into<String>, phonemes: Vec<String>) {
        let raw_key = key.into();
        let trimmed = raw_key.trim();
        match canonical_lang(lang) {
            "ja" => {
                self.ja.insert(kata_to_hira(trimmed), phonemes);
            }
            "sv" => {
                self.sv.insert(trimmed.to_lowercase(), phonemes);
            }
            _ => {
                self.en.insert(trimmed.to_ascii_lowercase(), phonemes);
            }
        }
    }

    /// Look up an override entry for `lang` and `key`.
    pub fn get(&self, lang: &str, key: &str) -> Option<&[String]> {
        let trimmed = key.trim();
        match canonical_lang(lang) {
            "ja" => self.ja.get(&kata_to_hira(trimmed)).map(|v| v.as_slice()),
            "sv" => self.sv.get(&trimmed.to_lowercase()).map(|v| v.as_slice()),
            _ => self.en.get(&trimmed.to_ascii_lowercase()).map(|v| v.as_slice()),
        }
    }
}

fn canonical_lang(lang: &str) -> &'static str {
    match lang.trim().to_ascii_lowercase().as_str() {
        "ja" | "jp" | "japanese" => "ja",
        "sv" | "se" | "swedish" => "sv",
        "en" | "eng" | "english" | "" => "en",
        _ => "other",
    }
}

/// Returns true if the lyric is an OpenSing continuation token (`-`, `+`, `—`, `ー`).
#[inline]
pub fn is_continue_lyric(lyric: &str) -> bool {
    matches!(lyric.trim(), "-" | "+" | "\u{2014}" | "\u{30FC}")
}

/// Convert Katakana (`U+30A1..=U+30F6`) to Hiragana (`code - 0x60`).
pub fn kata_to_hira(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        let code = ch as u32;
        if (0x30A1..=0x30F6).contains(&code) {
            if let Some(h) = char::from_u32(code - 0x60) {
                out.push(h);
                continue;
            }
        }
        out.push(ch);
    }
    out
}

/// MIT-licensed Japanese digraph table ported from OpenSing v0.2.0 (`opensing/g2p.py`).
const KANA_DIGRAPHS: [(&str, &[&str]); 41] = [
    ("きゃ", &["k", "y", "a"]),
    ("きゅ", &["k", "y", "u"]),
    ("きょ", &["k", "y", "o"]),
    ("しゃ", &["sh", "a"]),
    ("しゅ", &["sh", "u"]),
    ("しょ", &["sh", "o"]),
    ("ちゃ", &["ch", "a"]),
    ("ちゅ", &["ch", "u"]),
    ("ちょ", &["ch", "o"]),
    ("にゃ", &["n", "y", "a"]),
    ("にゅ", &["n", "y", "u"]),
    ("にょ", &["n", "y", "o"]),
    ("ひゃ", &["h", "y", "a"]),
    ("ひゅ", &["h", "y", "u"]),
    ("ひょ", &["h", "y", "o"]),
    ("みゃ", &["m", "y", "a"]),
    ("みゅ", &["m", "y", "u"]),
    ("みょ", &["m", "y", "o"]),
    ("りゃ", &["r", "y", "a"]),
    ("りゅ", &["r", "y", "u"]),
    ("りょ", &["r", "y", "o"]),
    ("ぎゃ", &["g", "y", "a"]),
    ("ぎゅ", &["g", "y", "u"]),
    ("ぎょ", &["g", "y", "o"]),
    ("じゃ", &["j", "a"]),
    ("じゅ", &["j", "u"]),
    ("じょ", &["j", "o"]),
    ("びゃ", &["b", "y", "a"]),
    ("びゅ", &["b", "y", "u"]),
    ("びょ", &["b", "y", "o"]),
    ("ぴゃ", &["p", "y", "a"]),
    ("ぴゅ", &["p", "y", "u"]),
    ("ぴょ", &["p", "y", "o"]),
    ("ふぁ", &["f", "a"]),
    ("ふぃ", &["f", "i"]),
    ("ふぇ", &["f", "e"]),
    ("ふぉ", &["f", "o"]),
    ("てぃ", &["t", "i"]),
    ("でぃ", &["d", "i"]),
    ("ゔぁ", &["v", "a"]),
    ("ゔぃ", &["v", "i"]),
];

fn lookup_kana_digraph(pair: &str) -> Option<&'static [&'static str]> {
    KANA_DIGRAPHS
        .iter()
        .find_map(|&(k, v)| if k == pair { Some(v) } else { None })
}

/// MIT-licensed Japanese monograph table ported from OpenSing v0.2.0 (`opensing/g2p.py`).
fn lookup_kana_mono(ch: char) -> Option<&'static [&'static str]> {
    let res: &'static [&'static str] = match ch {
        'あ' => &["a"],
        'い' => &["i"],
        'う' => &["u"],
        'え' => &["e"],
        'お' => &["o"],
        'か' => &["k", "a"],
        'き' => &["k", "i"],
        'く' => &["k", "u"],
        'け' => &["k", "e"],
        'こ' => &["k", "o"],
        'さ' => &["s", "a"],
        'し' => &["sh", "i"],
        'す' => &["s", "u"],
        'せ' => &["s", "e"],
        'そ' => &["s", "o"],
        'た' => &["t", "a"],
        'ち' => &["ch", "i"],
        'つ' => &["ts", "u"],
        'て' => &["t", "e"],
        'と' => &["t", "o"],
        'な' => &["n", "a"],
        'に' => &["n", "i"],
        'ぬ' => &["n", "u"],
        'ね' => &["n", "e"],
        'の' => &["n", "o"],
        'は' => &["h", "a"],
        'ひ' => &["h", "i"],
        'ふ' => &["f", "u"],
        'へ' => &["h", "e"],
        'ほ' => &["h", "o"],
        'ま' => &["m", "a"],
        'み' => &["m", "i"],
        'む' => &["m", "u"],
        'め' => &["m", "e"],
        'も' => &["m", "o"],
        'や' => &["y", "a"],
        'ゆ' => &["y", "u"],
        'よ' => &["y", "o"],
        'ら' => &["r", "a"],
        'り' => &["r", "i"],
        'る' => &["r", "u"],
        'れ' => &["r", "e"],
        'ろ' => &["r", "o"],
        'わ' => &["w", "a"],
        'を' => &["o"],
        'ん' => &["N"],
        'が' => &["g", "a"],
        'ぎ' => &["g", "i"],
        'ぐ' => &["g", "u"],
        'げ' => &["g", "e"],
        'ご' => &["g", "o"],
        'ざ' => &["z", "a"],
        'じ' => &["j", "i"],
        'ず' => &["z", "u"],
        'ぜ' => &["z", "e"],
        'ぞ' => &["z", "o"],
        'だ' => &["d", "a"],
        'ぢ' => &["j", "i"],
        'づ' => &["z", "u"],
        'で' => &["d", "e"],
        'ど' => &["d", "o"],
        'ば' => &["b", "a"],
        'び' => &["b", "i"],
        'ぶ' => &["b", "u"],
        'べ' => &["b", "e"],
        'ぼ' => &["b", "o"],
        'ぱ' => &["p", "a"],
        'ぴ' => &["p", "i"],
        'ぷ' => &["p", "u"],
        'ぺ' => &["p", "e"],
        'ぽ' => &["p", "o"],
        'ゔ' => &["v", "u"],
        'っ' => &["cl"],
        'ー' => &[],
        _ => return None,
    };
    Some(res)
}

#[inline]
fn is_kanji(ch: char) -> bool {
    let c = ch as u32;
    matches!(
        c,
        0x3400..=0x4DBF   // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0x20000..=0x2EE5F // Extensions B..I
        | 0x3005          // Ideographic iteration mark `々`
    )
}

#[inline]
fn is_ja_vowel_sym(s: &str) -> bool {
    matches!(s, "a" | "i" | "u" | "e" | "o")
}

/// Convert a Japanese kana lyric into OpenSing romaji/phoneme tokens.
/// Normalizes katakana to hiragana, handles digraphs, emits `"cl"` + `geminate_hold = true`
/// for small `っ`, prolongs the preceding vowel for inline `ー`, and warns on kanji or
/// unsupported characters instead of silently dropping them.
pub fn lyric_to_phonemes_ja(lyric: &str, overrides: Option<&G2pOverrides>) -> G2pResult {
    lyric_to_phonemes_ja_with_opts(lyric, overrides, false)
}

/// Japanese kana G2P with optional `おう` -> `o o` / `えい` -> `e e` long-vowel collapsing
/// (used when preparing timeline/label sequences).
pub fn lyric_to_phonemes_ja_with_opts(
    lyric: &str,
    overrides: Option<&G2pOverrides>,
    collapse_long_vowels: bool,
) -> G2pResult {
    let clean = kata_to_hira(lyric.trim());
    if clean.is_empty() {
        return G2pResult::default();
    }
    if let Some(ov) = overrides.and_then(|o| o.get("ja", &clean)) {
        let geminate_hold = ov.iter().any(|p| p == "cl" || p == "ja_cl");
        return G2pResult {
            phonemes: ov.to_vec(),
            warnings: Vec::new(),
            geminate_hold,
            is_continuation: false,
        };
    }

    let chars: Vec<char> = clean.chars().collect();
    let mut phonemes: Vec<String> = Vec::with_capacity(chars.len() * 2);
    let mut warnings: Vec<String> = Vec::new();
    let mut kanji_dropped: Vec<char> = Vec::new();
    let mut other_dropped: Vec<char> = Vec::new();
    let mut geminate_hold = false;

    let mut i = 0usize;
    while i < chars.len() {
        if i + 1 < chars.len() {
            let mut pair = String::with_capacity(8);
            pair.push(chars[i]);
            pair.push(chars[i + 1]);
            if let Some(dg) = lookup_kana_digraph(&pair) {
                for &tok in dg {
                    push_ja_token(&mut phonemes, tok, collapse_long_vowels);
                }
                i += 2;
                continue;
            }
        }

        let ch = chars[i];
        if ch == 'ー' {
            if let Some(prev_v) = phonemes.iter().rev().find(|s| is_ja_vowel_sym(s.as_str())) {
                let held = prev_v.clone();
                phonemes.push(held);
            }
            i += 1;
            continue;
        }

        if let Some(mono) = lookup_kana_mono(ch) {
            if ch == 'っ' {
                geminate_hold = true;
            }
            for &tok in mono {
                push_ja_token(&mut phonemes, tok, collapse_long_vowels);
            }
        } else if is_kanji(ch) {
            kanji_dropped.push(ch);
        } else if !ch.is_whitespace() && !is_ignorable_punct(ch) {
            other_dropped.push(ch);
        }
        i += 1;
    }

    if !kanji_dropped.is_empty() {
        let kstr: String = kanji_dropped.iter().collect();
        warnings.push(format!(
            "Unsupported kanji in Japanese lyric '{}' (convert to kana or add g2p/ja.json override): {}",
            lyric.trim(),
            kstr
        ));
    }
    if !other_dropped.is_empty() {
        let ostr: String = other_dropped.iter().collect();
        warnings.push(format!(
            "Dropped unsupported characters in Japanese lyric '{}': {}",
            lyric.trim(),
            ostr
        ));
    }
    if phonemes.is_empty() {
        phonemes.push("a".to_string());
    }

    G2pResult {
        phonemes,
        warnings,
        geminate_hold,
        is_continuation: false,
    }
}

fn push_ja_token(out: &mut Vec<String>, tok: &str, collapse_long_vowels: bool) {
    if collapse_long_vowels {
        if let Some(prev) = out.last() {
            if (prev == "o" && tok == "u") || (prev == "e" && tok == "i") {
                let held = prev.clone();
                out.push(held);
                return;
            }
        }
    }
    out.push(tok.to_string());
}

#[inline]
fn is_ignorable_punct(ch: char) -> bool {
    matches!(
        ch,
        ',' | '.' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}'
            | '、' | '。' | '！' | '？' | '「' | '」' | '『' | '』' | '・'
    )
}

/// Swedish singing word map harvested from Ursula `studio/ursula_server.py` (27 entries).
pub const SWEDISH_WORD_MAP: [(&str, &[&str]); 27] = [
    ("snälla", &["s", "n", "eh", "l", "aa"]),
    ("skynda", &["sh", "uw", "n", "d", "aa"]),
    ("inte", &["iy", "n", "t", "eh"]),
    ("fredag", &["f", "r", "eh", "d", "aa", "g"]),
    ("kväll", &["k", "v", "eh", "l"]),
    ("staden", &["s", "t", "aa", "d", "eh", "n"]),
    ("vaknar", &["v", "aa", "k", "n", "aa", "r"]),
    ("jag", &["y", "aa", "g"]),
    ("står", &["s", "t", "ao", "r"]),
    ("hjärtat", &["y", "eh", "r", "t", "aa", "t"]),
    ("drömmar", &["d", "r", "er", "m", "aa", "r"]),
    ("stjärna", &["sh", "eh", "r", "n", "aa"]),
    ("musik", &["m", "uw", "s", "iy", "k"]),
    ("dansar", &["d", "aa", "n", "s", "aa", "r"]),
    ("frihet", &["f", "r", "iy", "hh", "eh", "t"]),
    ("luften", &["l", "uw", "f", "t", "eh", "n"]),
    ("känn", &["sh", "eh", "n"]),
    ("låt", &["l", "ao", "t"]),
    ("mig", &["m", "eh", "y"]),
    ("förstå", &["f", "er", "sh", "t", "ao"]),
    ("sol", &["s", "ow", "l"]),
    ("kaffe", &["k", "aa", "f", "eh"]),
    ("vänner", &["v", "eh", "n", "er"]),
    ("ler", &["l", "eh", "r"]),
    ("röst", &["r", "er", "s", "t"]),
    ("andas", &["aa", "n", "d", "aa", "s"]),
    ("landa", &["l", "aa", "n", "d", "aa"]),
];

fn lookup_swedish_word(w: &str) -> Option<&'static [&'static str]> {
    SWEDISH_WORD_MAP
        .iter()
        .find_map(|&(k, v)| if k == w { Some(v) } else { None })
}

#[inline]
fn is_sv_front_vowel(ch: char) -> bool {
    matches!(ch, 'e' | 'i' | 'y' | 'ä' | 'ö' | 'é')
}

#[inline]
fn is_sv_vowel(ch: char) -> bool {
    matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'å' | 'ä' | 'ö' | 'é')
}

fn sv_word_rules(word: &str) -> Vec<&'static str> {
    let chars: Vec<char> = word.chars().collect();
    let n = chars.len();
    let mut out: Vec<&'static str> = Vec::with_capacity(n + 2);
    let mut i = 0usize;

    while i < n {
        // Trigraphs
        if i + 2 < n {
            let tri = (chars[i], chars[i + 1], chars[i + 2]);
            match tri {
                ('s', 'k', 'j') | ('s', 't', 'j') | ('s', 'c', 'h') => {
                    out.push("sh");
                    i += 3;
                    continue;
                }
                _ => {}
            }
        }

        // Digraphs
        if i + 1 < n {
            let c0 = chars[i];
            let c1 = chars[i + 1];
            match (c0, c1) {
                ('s', 'j') | ('t', 'j') | ('k', 'j') | ('c', 'h') => {
                    out.push("sh");
                    i += 2;
                    continue;
                }
                ('s', 'k') if i + 2 < n && is_sv_front_vowel(chars[i + 2]) => {
                    out.push("sh");
                    i += 2;
                    continue;
                }
                ('h', 'j') | ('l', 'j') | ('d', 'j') | ('g', 'j') if i == 0 => {
                    out.push("y");
                    i += 2;
                    continue;
                }
                ('n', 'g') => {
                    out.push("ng");
                    i += 2;
                    continue;
                }
                ('n', 'k') => {
                    out.extend_from_slice(&["ng", "k"]);
                    i += 2;
                    continue;
                }
                ('c', 'k') => {
                    out.push("k");
                    i += 2;
                    continue;
                }
                ('r', 's') => {
                    out.push("sh");
                    i += 2;
                    continue;
                }
                ('p', 'h') => {
                    out.push("f");
                    i += 2;
                    continue;
                }
                ('t', 'h') => {
                    out.push("t");
                    i += 2;
                    continue;
                }
                _ => {}
            }
            // Collapse double consonants
            if c0 == c1 && !is_sv_vowel(c0) {
                i += 1;
                continue;
            }
        }

        let ch = chars[i];
        let next = chars.get(i + 1).copied();
        match ch {
            'a' => out.push("aa"),
            'e' => out.push("eh"),
            'é' => out.push("ey"),
            'i' | 'y' => out.push("iy"),
            'o' => out.push("ow"),
            'u' => out.push("uw"),
            'å' => out.push("ao"),
            'ä' => out.push("eh"),
            'ö' => out.push("er"),
            'b' => out.push("b"),
            'c' => {
                if next.map(is_sv_front_vowel).unwrap_or(false) {
                    out.push("s");
                } else {
                    out.push("k");
                }
            }
            'd' => out.push("d"),
            'f' => out.push("f"),
            'g' => {
                if i == 0 && next.map(is_sv_front_vowel).unwrap_or(false) {
                    out.push("y");
                } else {
                    out.push("g");
                }
            }
            'h' => out.push("hh"),
            'j' => out.push("y"),
            'k' => {
                if i == 0 && next.map(is_sv_front_vowel).unwrap_or(false) {
                    out.push("sh");
                } else {
                    out.push("k");
                }
            }
            'l' => out.push("l"),
            'm' => out.push("m"),
            'n' => out.push("n"),
            'p' => out.push("p"),
            'q' => out.push("k"),
            'r' => out.push("r"),
            's' | 'z' => out.push("s"),
            't' => out.push("t"),
            'v' | 'w' => out.push("v"),
            'x' => out.extend_from_slice(&["k", "s"]),
            _ => {}
        }
        i += 1;
    }

    if out.is_empty() {
        out.push("aa");
    }
    out
}

/// Convert a Swedish word or phrase into Ursula 42-phoneme symbols.
/// Lookup order: `overrides` (`g2p/sv.json`) -> `SWEDISH_WORD_MAP` -> Swedish rule fallback.
pub fn lyric_to_phonemes_sv(lyric: &str, overrides: Option<&G2pOverrides>) -> G2pResult {
    let trimmed = lyric.trim();
    if trimmed.is_empty() {
        return G2pResult::default();
    }

    let lower_full = trimmed.to_lowercase();
    if let Some(ov) = overrides.and_then(|o| o.get("sv", &lower_full)) {
        return G2pResult {
            phonemes: ov.to_vec(),
            warnings: Vec::new(),
            geminate_hold: false,
            is_continuation: false,
        };
    }

    let mut phonemes: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    for raw_tok in trimmed.split_whitespace() {
        let cleaned: String = raw_tok
            .chars()
            .filter(|c| c.is_alphabetic() || *c == '\'')
            .flat_map(|c| c.to_lowercase())
            .collect();
        if cleaned.is_empty() {
            continue;
        }
        if let Some(ov) = overrides.and_then(|o| o.get("sv", &cleaned)) {
            phonemes.extend(ov.iter().cloned());
        } else if let Some(phs) = lookup_swedish_word(&cleaned) {
            phonemes.extend(phs.iter().map(|&s| s.to_string()));
        } else {
            let alpha: String = cleaned.chars().filter(|c| c.is_alphabetic()).collect();
            if !alpha.is_empty() {
                phonemes.extend(sv_word_rules(&alpha).into_iter().map(str::to_string));
            }
        }
    }

    if phonemes.is_empty() {
        warnings.push(format!("No Swedish phonemes resolved for '{}'", trimmed));
        phonemes.push("aa".to_string());
    }

    G2pResult {
        phonemes,
        warnings,
        geminate_hold: false,
        is_continuation: false,
    }
}

/// Convert an English word or phrase into phonemes using `overrides` (`g2p/en.json`) first,
/// then Ursula's built-in lexicon, embedded BSD-2-Clause CMUdict, and rule fallback.
pub fn lyric_to_phonemes_en(lyric: &str, overrides: Option<&G2pOverrides>) -> G2pResult {
    let trimmed = lyric.trim();
    if trimmed.is_empty() {
        return G2pResult::default();
    }

    let mut phonemes: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    for raw_tok in trimmed.split_whitespace() {
        let cleaned: String = raw_tok
            .chars()
            .map(|c| match c {
                '\u{2019}' | '\u{2018}' => '\'',
                other => other,
            })
            .filter(|c| c.is_ascii_alphabetic() || *c == '\'')
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if cleaned.is_empty() {
            continue;
        }
        if let Some(ov) = overrides.and_then(|o| o.get("en", &cleaned)) {
            phonemes.extend(ov.iter().cloned());
        } else {
            phonemes.extend(word_to_phonemes(&cleaned).into_iter().map(str::to_string));
        }
    }

    if phonemes.is_empty() {
        warnings.push(format!("No English phonemes resolved for '{}'", trimmed));
        phonemes.push("aa".to_string());
    }

    G2pResult {
        phonemes,
        warnings,
        geminate_hold: false,
        is_continuation: false,
    }
}

/// Unified multilingual lyric-to-phoneme front-end.
/// Precedence:
/// 1. `explicit_phonemes` (e.g. `phonemes: "K AO F"` in `.oscore`)
/// 2. Continuation markers (`-`, `+`, `—`, `ー`)
/// 3. Language override dictionary (`g2p/{en,ja,sv}.json`)
/// 4. Built-in lexicon / kana tables / rule fallback
pub fn lyric_to_phonemes_lang(
    lyric: &str,
    lang: &str,
    overrides: Option<&G2pOverrides>,
    explicit_phonemes: Option<&str>,
) -> G2pResult {
    if let Some(raw_ph) = explicit_phonemes {
        let trimmed = raw_ph.trim();
        if !trimmed.is_empty() {
            let phonemes: Vec<String> = trimmed.split_whitespace().map(str::to_string).collect();
            let geminate_hold = phonemes.iter().any(|p| p == "cl" || p == "ja_cl");
            return G2pResult {
                phonemes,
                warnings: Vec::new(),
                geminate_hold,
                is_continuation: false,
            };
        }
    }

    if is_continue_lyric(lyric) {
        return G2pResult {
            phonemes: Vec::new(),
            warnings: Vec::new(),
            geminate_hold: false,
            is_continuation: true,
        };
    }

    match canonical_lang(lang) {
        "ja" => lyric_to_phonemes_ja(lyric, overrides),
        "sv" => lyric_to_phonemes_sv(lyric, overrides),
        "en" => lyric_to_phonemes_en(lyric, overrides),
        _ => {
            let mut res = lyric_to_phonemes_en(lyric, overrides);
            res.warnings.insert(
                0,
                format!(
                    "Unsupported language '{}'; falling back to English G2P",
                    lang
                ),
            );
            res
        }
    }
}

/// Returns true if `token` is a vowel symbol in OpenSing ARPAbet, Japanese romaji/`ja_*`,
/// or Ursula's 42-phoneme set (excluding `sil`/`br`).
pub fn is_vowel_symbol(token: &str) -> bool {
    let stripped = token
        .trim()
        .strip_prefix("ja_")
        .unwrap_or(token.trim())
        .trim_end_matches(|c: char| c.is_ascii_digit());
    matches!(
        stripped,
        "a" | "i" | "u" | "e" | "o"
    ) || matches!(
        stripped.to_ascii_uppercase().as_str(),
        "AA" | "AE" | "AH" | "AO" | "AW" | "AY" | "EH" | "ER" | "EY"
            | "IH" | "IY" | "OW" | "OY" | "UH" | "UW" | "AX"
    )
}

/// Map an OpenSing ARPAbet, `ja_*`, Japanese romaji, or Ursula phoneme token into
/// Ursula's 42-phoneme IDs (`0..=41`).
///
/// - `SP`/`SIL`/`PAU` -> `[0]` (`sil`), `AP`/`BR`/`BREATH` -> `[1]` (`br`)
/// - `cl`/`ja_cl` -> `Ok(vec![])` (geminate duration hold, not emitted)
/// - `ja_ts`/`ts` -> `[35, 33]` (`t`, `s`)
/// - Unknown symbols -> `Err(trimmed_token)` (never panics).
pub fn opensing_token_to_ursula_ids_checked(token: &str) -> Result<Vec<usize>, String> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    // Explicit Japanese `ja_*` tokens (per REA_ORACLE_SPEC.md §1.6.C)
    if let Some(ja) = trimmed.strip_prefix("ja_") {
        return match ja {
            "a" => Ok(vec![2]),      // aa
            "i" => Ok(vec![12]),     // iy
            "u" => Ok(vec![16]),     // uw
            "e" => Ok(vec![8]),      // eh
            "o" => Ok(vec![13]),     // ow
            "N" => Ok(vec![29]),     // n
            "cl" => Ok(Vec::new()),  // geminate hold, not emitted
            "ts" => Ok(vec![35, 33]),// t s
            "sh" => Ok(vec![34]),    // sh
            "ch" => Ok(vec![19]),    // ch
            "j" => Ok(vec![25]),     // jh
            "h" => Ok(vec![24]),     // hh
            "r" => Ok(vec![32]),     // r
            "k" => Ok(vec![26]),     // k
            "g" => Ok(vec![23]),     // g
            "s" => Ok(vec![33]),     // s
            "z" => Ok(vec![40]),     // z
            "t" => Ok(vec![35]),     // t
            "d" => Ok(vec![20]),     // d
            "n" => Ok(vec![29]),     // n
            "b" => Ok(vec![18]),     // b
            "p" => Ok(vec![31]),     // p
            "m" => Ok(vec![28]),     // m
            "y" => Ok(vec![39]),     // y
            "w" => Ok(vec![38]),     // w
            "f" => Ok(vec![22]),     // f
            "v" => Ok(vec![37]),     // v
            _ => Err(trimmed.to_string()),
        };
    }

    // Exact bare Japanese romaji tokens emitted by `lyric_to_phonemes_ja`
    match trimmed {
        "a" => return Ok(vec![2]),       // aa
        "i" => return Ok(vec![12]),      // iy
        "u" => return Ok(vec![16]),      // uw
        "e" => return Ok(vec![8]),       // eh
        "o" => return Ok(vec![13]),      // ow
        "N" => return Ok(vec![29]),      // n
        "cl" => return Ok(Vec::new()),   // geminate hold, not emitted
        "ts" => return Ok(vec![35, 33]), // t s
        "j" => return Ok(vec![25]),      // jh
        _ => {}
    }

    // OpenSing ARPAbet / Ursula 42-phoneme symbols (case-insensitive, stress digits stripped)
    let stripped = trimmed.trim_end_matches(|c: char| c.is_ascii_digit());
    let lower = stripped.to_ascii_lowercase();
    match lower.as_str() {
        "sp" | "sil" | "pau" => Ok(vec![PH_SIL]),
        "ap" | "br" | "breath" => Ok(vec![PH_BR]),
        "h" => Ok(vec![24]), // hh
        other => PHONEMES
            .iter()
            .position(|&p| p == other)
            .map(|id| vec![id])
            .ok_or_else(|| trimmed.to_string()),
    }
}

/// Lossy, panic-free wrapper returning Ursula 42-phoneme IDs (`vec![]` for `cl`/`ja_cl` or unknown tokens).
pub fn opensing_token_to_ursula_ids(token: &str) -> Vec<usize> {
    opensing_token_to_ursula_ids_checked(token).unwrap_or_default()
}

/// Convert a slice of OpenSing/JA/SV/Ursula phoneme symbols into `(ursula_ids, warnings)`.
pub fn phonemes_to_ursula_ids(tokens: &[String]) -> (Vec<usize>, Vec<String>) {
    let mut ids = Vec::with_capacity(tokens.len());
    let mut warnings = Vec::new();
    for tok in tokens {
        match opensing_token_to_ursula_ids_checked(tok) {
            Ok(mut mapped) => ids.append(&mut mapped),
            Err(unknown) => warnings.push(format!(
                "Unknown phoneme symbol '{}' skipped in 42-phoneme bridge",
                unknown
            )),
        }
    }
    (ids, warnings)
}

// =============================================================================
// Minimal Zero-Dependency RFC 8259 Parser for `g2p/{en,ja,sv}.json`
// =============================================================================

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(format!(
                "expected '{}' at byte {}, found '{}'",
                expected as char, self.pos, b as char
            )),
            None => Err(format!(
                "expected '{}' at byte {}, found EOF",
                expected as char, self.pos
            )),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX escape".to_string());
        }
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.bytes[self.pos];
            self.pos += 1;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(format!("invalid hex digit '{}' in \\u escape", b as char)),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "truncated escape sequence".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("unpaired high UTF-16 surrogate".to_string());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid low UTF-16 surrogate".to_string());
                            }
                            let cp = 0x10000
                                + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "invalid Unicode codepoint".to_string())?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err("unpaired low UTF-16 surrogate".to_string());
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| "invalid Unicode codepoint".to_string())?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!("invalid escape '\\{}' at byte {}", other as char, self.pos))
                    }
                }
            } else if b < 0x20 {
                return Err(format!("unescaped control character 0x{:02X}", b));
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                // Re-decode a valid UTF-8 sequence starting at self.pos - 1.
                let start = self.pos - 1;
                let width = if b & 0xE0 == 0xC0 {
                    2
                } else if b & 0xF0 == 0xE0 {
                    3
                } else if b & 0xF8 == 0xF0 {
                    4
                } else {
                    return Err(format!("invalid UTF-8 lead byte 0x{:02X}", b));
                };
                let end = start + width;
                let slice = self
                    .bytes
                    .get(start..end)
                    .ok_or_else(|| "truncated UTF-8 sequence".to_string())?;
                let s = std::str::from_utf8(slice)
                    .map_err(|_| "invalid UTF-8 sequence in JSON string".to_string())?;
                out.push_str(s);
                self.pos = end;
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_string_array(&mut self) -> Result<Vec<String>, String> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_string()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                Some(b) => {
                    return Err(format!(
                        "expected ',' or ']' at byte {}, found '{}'",
                        self.pos, b as char
                    ))
                }
                None => return Err("unterminated JSON array".to_string()),
            }
        }
    }
}

fn parse_override_json(json: &str) -> Result<BTreeMap<String, Vec<String>>, String> {
    let mut cur = JsonCursor::new(json);
    cur.expect_byte(b'{')?;
    cur.skip_ws();
    let mut map = BTreeMap::new();
    if cur.peek() == Some(b'}') {
        cur.pos += 1;
        cur.skip_ws();
        if cur.pos != cur.bytes.len() {
            return Err("trailing characters after JSON object".to_string());
        }
        return Ok(map);
    }
    loop {
        let key = cur.parse_string()?;
        cur.expect_byte(b':')?;
        let vals = cur.parse_string_array()?;
        map.insert(key, vals);
        cur.skip_ws();
        match cur.peek() {
            Some(b',') => {
                cur.pos += 1;
            }
            Some(b'}') => {
                cur.pos += 1;
                cur.skip_ws();
                if cur.pos != cur.bytes.len() {
                    return Err("trailing characters after JSON object".to_string());
                }
                return Ok(map);
            }
            Some(b) => {
                return Err(format!(
                    "expected ',' or '}}' at byte {}, found '{}'",
                    cur.pos, b as char
                ))
            }
            None => return Err("unterminated JSON object".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_existing_en_lexicon_and_override_precedence() {
        assert_eq!(word_to_phonemes("midnight"), vec!["m", "ih", "d", "n", "ay", "t"]);
        assert_eq!(word_to_phonemes("the"), vec!["dh", "ax"]);
        assert_eq!(word_to_phonemes("she"), vec!["sh", "iy"]);
        assert_eq!(lyrics_to_phonemes("sing the song").first(), Some(&"br"));

        let ov = G2pOverrides::from_json_str(
            "en",
            r#"{"midnight": ["M", "AY", "T"], "through": ["TH", "R", "UW"], "coffee": ["K", "AO", "F", "IY"]}"#,
        )
        .expect("en override json parse failed");

        let r1 = lyric_to_phonemes_lang("Midnight", "en", Some(&ov), None);
        assert_eq!(r1.phonemes, vec!["M", "AY", "T"]);
        assert!(r1.warnings.is_empty());

        let r2 = lyric_to_phonemes_lang("through", "en", Some(&ov), None);
        assert_eq!(r2.phonemes, vec!["TH", "R", "UW"]);

        let r3 = lyric_to_phonemes_lang("coffee", "en", Some(&ov), None);
        assert_eq!(r3.phonemes, vec!["K", "AO", "F", "IY"]);

        // Explicit phonemes override even override dictionary and continuation tokens
        let r4 = lyric_to_phonemes_lang("-", "en", Some(&ov), Some("K AO F"));
        assert_eq!(r4.phonemes, vec!["K", "AO", "F"]);
        assert!(!r4.is_continuation);

        // Continuation marker with no explicit override
        let r5 = lyric_to_phonemes_lang("-", "en", Some(&ov), None);
        assert!(r5.is_continuation);
        assert!(r5.phonemes.is_empty());
    }

    #[test]
    fn test_ja_hiragana_katakana_digraphs_geminate_prolong_and_kanji_warning() {
        assert_eq!(kata_to_hira("キャシュチョ"), "きゃしゅちょ");

        let r1 = lyric_to_phonemes_ja("ひびけ", None);
        assert_eq!(r1.phonemes, vec!["h", "i", "b", "i", "k", "e"]);
        assert!(!r1.geminate_hold);
        assert!(r1.warnings.is_empty());

        let r2 = lyric_to_phonemes_ja("きゃしゅちょ", None);
        assert_eq!(r2.phonemes, vec!["k", "y", "a", "sh", "u", "ch", "o"]);

        // Katakana + digraph normalization
        let r3 = lyric_to_phonemes_ja("シャ", None);
        assert_eq!(r3.phonemes, vec!["sh", "a"]);

        // Small tsu geminate marker & flag
        let r4 = lyric_to_phonemes_ja("きって", None);
        assert_eq!(r4.phonemes, vec!["k", "i", "cl", "t", "e"]);
        assert!(r4.geminate_hold);

        // `ん` + `ー` vowel prolongation
        let r5 = lyric_to_phonemes_ja("ラーメン", None);
        assert_eq!(r5.phonemes, vec!["r", "a", "a", "m", "e", "N"]);
        assert!(r5.warnings.is_empty());

        // Long-vowel collapsing option (`おう` -> `o o`, `えい` -> `e e`)
        let r_raw = lyric_to_phonemes_ja_with_opts("おうえい", None, false);
        assert_eq!(r_raw.phonemes, vec!["o", "u", "e", "i"]);
        let r_col = lyric_to_phonemes_ja_with_opts("おうえい", None, true);
        assert_eq!(r_col.phonemes, vec!["o", "o", "e", "e"]);

        // Kanji warning instead of silent corruption
        let r_kanji = lyric_to_phonemes_ja("愛", None);
        assert_eq!(r_kanji.phonemes, vec!["a"]);
        assert!(!r_kanji.warnings.is_empty());
        assert!(r_kanji.warnings[0].contains("kanji"));

        // JA override handles kanji cleanly without warning
        let ov = G2pOverrides::from_json_str("ja", "{\"愛\": [\"a\", \"i\"]}")
            .expect("ja override json parse failed");
        let r_ov = lyric_to_phonemes_lang("愛", "ja", Some(&ov), None);
        assert_eq!(r_ov.phonemes, vec!["a", "i"]);
        assert!(r_ov.warnings.is_empty());

        // Escaped unicode override key
        let ov_u = G2pOverrides::from_json_str("ja", r#"{"\u3042\u3044": ["a", "i"]}"#)
            .expect("escaped unicode json parse failed");
        assert_eq!(ov_u.get("ja", "あい"), Some(&["a".to_string(), "i".to_string()][..]));
    }

    #[test]
    fn test_sv_word_map_rules_and_overrides() {
        assert_eq!(SWEDISH_WORD_MAP.len(), 27);
        for &(word, expected) in &SWEDISH_WORD_MAP {
            let res = lyric_to_phonemes_lang(word, "sv", None, None);
            let exp: Vec<String> = expected.iter().map(|s| s.to_string()).collect();
            assert_eq!(res.phonemes, exp, "SWEDISH_WORD_MAP mismatch for '{}'", word);
            for p in &res.phonemes {
                assert!(
                    phoneme_to_id(p).is_some(),
                    "Swedish phoneme '{}' for '{}' not in 42-phoneme set",
                    p,
                    word
                );
            }
        }

        // Case-insensitive + Unicode `å/ä/ö`
        let r_caps = lyric_to_phonemes_sv("SNÄLLA", None);
        assert_eq!(r_caps.phonemes, vec!["s", "n", "eh", "l", "aa"]);

        // Rule fallback for unknown Swedish word
        let r_oov = lyric_to_phonemes_sv("stjärnor", None);
        assert_eq!(r_oov.phonemes[0], "sh");
        for p in &r_oov.phonemes {
            assert!(phoneme_to_id(p).is_some());
        }

        // Override beats SWEDISH_WORD_MAP
        let ov = G2pOverrides::from_json_str("sv", r#"{"sol": ["s", "ao", "l"]}"#)
            .expect("sv override parse failed");
        let r_ov = lyric_to_phonemes_lang("sol", "sv", Some(&ov), None);
        assert_eq!(r_ov.phonemes, vec!["s", "ao", "l"]);
    }

    #[test]
    fn test_opensing_to_ursula_42_phoneme_bridge_and_json_errors() {
        assert_eq!(opensing_token_to_ursula_ids("SP"), vec![PH_SIL]);
        assert_eq!(opensing_token_to_ursula_ids("AP"), vec![PH_BR]);
        assert_eq!(opensing_token_to_ursula_ids("H"), vec![24]);
        assert_eq!(opensing_token_to_ursula_ids("AA1"), vec![2]);
        assert_eq!(opensing_token_to_ursula_ids("ZH"), vec![41]);
        assert_eq!(opensing_token_to_ursula_ids("ja_a"), vec![2]);
        assert_eq!(opensing_token_to_ursula_ids("ja_i"), vec![12]);
        assert_eq!(opensing_token_to_ursula_ids("ja_u"), vec![16]);
        assert_eq!(opensing_token_to_ursula_ids("ja_e"), vec![8]);
        assert_eq!(opensing_token_to_ursula_ids("ja_o"), vec![13]);
        assert_eq!(opensing_token_to_ursula_ids("ja_N"), vec![29]);
        assert_eq!(opensing_token_to_ursula_ids("ja_ts"), vec![35, 33]);
        assert_eq!(opensing_token_to_ursula_ids("ja_j"), vec![25]);
        assert_eq!(opensing_token_to_ursula_ids("ja_h"), vec![24]);
        assert_eq!(opensing_token_to_ursula_ids("ja_cl"), Vec::<usize>::new());
        assert_eq!(opensing_token_to_ursula_ids("cl"), Vec::<usize>::new());

        // Unknown symbol safety: zero panics, returns Err / warning
        assert!(opensing_token_to_ursula_ids_checked("UNKNOWN_XYZ").is_err());
        assert!(opensing_token_to_ursula_ids("UNKNOWN_XYZ").is_empty());
        let (ids, warns) = phonemes_to_ursula_ids(&[
            "K".to_string(),
            "NOPE".to_string(),
            "ja_cl".to_string(),
            "AO0".to_string(),
        ]);
        assert_eq!(ids, vec![26, 5]);
        assert_eq!(warns.len(), 1);

        // Malformed JSON error safety
        assert!(G2pOverrides::from_json_str("en", "{bad}").is_err());
        assert!(G2pOverrides::from_json_str("en", r#"{"a": "not-array"}"#).is_err());
        assert!(G2pOverrides::from_json_str("en", r#"{"a": ["ok"]} trailing"#).is_err());
        assert!(G2pOverrides::from_json_str("en", r#"["array"]"#).is_err());
        assert!(G2pOverrides::from_json_str("en", r#"{"a": ["\uD800"]}"#).is_err());

        // Directory loader (`g2p/{en,ja,sv}.json`)
        let dir = std::env::temp_dir().join(format!("ursula-g2p-ov-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir temp g2p dir");
        std::fs::write(dir.join("en.json"), r#"{"hola": ["HH", "OW", "L", "AA"]}"#)
            .expect("write en.json");
        std::fs::write(dir.join("ja.json"), r#"{"ハシ": ["h", "a", "sh", "i"]}"#)
            .expect("write ja.json");
        std::fs::write(dir.join("sv.json"), r#"{"kaffe": ["k", "ae", "f", "eh"]}"#)
            .expect("write sv.json");
        let loaded = G2pOverrides::load_from_dir(&dir).expect("load_from_dir failed");
        assert_eq!(
            lyric_to_phonemes_lang("hola", "en", Some(&loaded), None).phonemes,
            vec!["HH", "OW", "L", "AA"]
        );
        assert_eq!(
            lyric_to_phonemes_lang("はし", "ja", Some(&loaded), None).phonemes,
            vec!["h", "a", "sh", "i"]
        );
        assert_eq!(
            lyric_to_phonemes_lang("kaffe", "sv", Some(&loaded), None).phonemes,
            vec!["k", "ae", "f", "eh"]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_cmudict_notorious_words_punctuation_contractions_and_oov() {
        // Sanity check embedded BSD-2-Clause CMUdict loaded cleanly.
        let dict = cmudict();
        assert!(dict.len() > 120_000, "unexpectedly small cmudict: {}", dict.len());

        // Notorious PR #12 mispronunciations match CMUdict (lowercased, stress digits stripped).
        let cases: &[(&str, &[&str])] = &[
            ("police", &["p", "ah", "l", "iy", "s"]),
            ("POLICE", &["p", "ah", "l", "iy", "s"]),
            ("police!", &["p", "ah", "l", "iy", "s"]),
            ("knight", &["n", "ay", "t"]),
            ("(knight)", &["n", "ay", "t"]),
            ("'knight'", &["n", "ay", "t"]),
            ("colonel", &["k", "er", "n", "ah", "l"]),
            ("colonel,", &["k", "er", "n", "ah", "l"]),
            ("though", &["dh", "ow"]),
            ("though...", &["dh", "ow"]),
            ("enough", &["ih", "n", "ah", "f"]),
            ("enough?", &["ih", "n", "ah", "f"]),
            ("knife", &["n", "ay", "f"]),
            ("read", &["r", "eh", "d"]),
            ("island", &["ay", "l", "ah", "n", "d"]),
            ("castle", &["k", "ae", "s", "ah", "l"]),
            ("debt", &["d", "eh", "t"]),
            ("doubt", &["d", "aw", "t"]),
            ("subtle", &["s", "ah", "t", "ah", "l"]),
            ("Wednesday", &["w", "eh", "n", "z", "d", "iy"]),
            ("salmon", &["s", "ae", "m", "ah", "n"]),
            ("sword", &["s", "ao", "r", "d"]),
            ("receipt", &["r", "ih", "s", "iy", "t"]),
            // Contractions, leading apostrophes, smart apostrophes, possessives
            ("didn't", &["d", "ih", "d", "ah", "n", "t"]),
            ("didn\u{2019}t", &["d", "ih", "d", "ah", "n", "t"]),
            ("don't", &["d", "ow", "n", "t"]),
            ("won't", &["w", "ow", "n", "t"]),
            ("can't", &["k", "ae", "n", "t"]),
            ("it's", &["ih", "t", "s"]),
            ("'bout", &["b", "aw", "t"]),
            ("'cause", &["k", "ah", "z"]),
            ("police's", &["p", "ah", "l", "iy", "s", "ih", "z"]),
            ("police\u{2019}s", &["p", "ah", "l", "iy", "s", "ih", "z"]),
            ("knight's", &["n", "ay", "t", "s"]),
        ];
        for &(word, expected) in cases {
            assert_eq!(word_to_phonemes(word), expected, "CMUdict mismatch for {word:?}");
        }

        // Inflectional suffixes on known stems
        assert_eq!(
            word_to_phonemes("policed"),
            vec!["p", "ah", "l", "iy", "s", "t"]
        );
        assert_eq!(
            word_to_phonemes("knightly"),
            vec!["n", "ay", "t", "l", "iy"]
        );

        // Built-in function-word schwa reduction remains preserved over CMUdict.
        assert_eq!(word_to_phonemes("the"), vec!["dh", "ax"]);
        assert_eq!(word_to_phonemes("to"), vec!["t", "ax"]);

        // OOV words gracefully fall back to letter-to-sound rules with valid 42-phoneme IDs.
        assert_eq!(lookup_cmudict("zqxjkv"), None);
        let oov = word_to_phonemes("zqxjkv");
        assert!(!oov.is_empty());
        for ph in &oov {
            assert!(
                phoneme_to_id(ph).is_some(),
                "invalid OOV fallback phoneme {ph:?}"
            );
        }

        // Phrase-level English G2P handles smart quotes and punctuation cleanly.
        let phrase = lyric_to_phonemes_en("Police! Didn\u{2019}t the colonel read enough?", None);
        assert!(phrase.phonemes.starts_with(&[
            "p".to_string(),
            "ah".to_string(),
            "l".to_string(),
            "iy".to_string(),
            "s".to_string(),
        ]));
        assert!(phrase.phonemes.contains(&"dh".to_string()));
        assert!(phrase.phonemes.contains(&"er".to_string()));
    }

    #[test]
    fn test_cmudict_variant_comments_stress_and_uncompressed_path() {
        // Matches PR #12 `python/data/cmudict.dict.gz` syntax: uppercase phones,
        // numeric stress digits, inline `#` comments, and `(2)`/`(3)` variant entries.
        let sample = "\
;;; header comment
police P AH0 L IY1 S # noun
read R EH1 D
read(2) R IY1 D
didn't D IH1 D AH0 N T
didn't(2) D IH1 D N T
didn't(3) D IH1 D AH0 N
colonel K ER1 N AH0 L
knight N AY1 T
";
        let d = CmuDict::from_text(sample);
        assert_eq!(d.len(), 5);
        assert_eq!(d.lookup("POLICE"), Some(vec!["p", "ah", "l", "iy", "s"]));
        // Primary pronunciation wins over `(2)`.
        assert_eq!(d.lookup("read"), Some(vec!["r", "eh", "d"]));
        assert_eq!(d.lookup("didn't"), Some(vec!["d", "ih", "d", "ah", "n", "t"]));
        assert_eq!(d.lookup("colonel"), Some(vec!["k", "er", "n", "ah", "l"]));
        assert_eq!(d.lookup("knight"), Some(vec!["n", "ay", "t"]));
        assert_eq!(d.lookup("missing"), None);

        // Uncompressed file loader round-trip.
        let path = std::env::temp_dir().join(format!("ursula-cmudict-{}.dict", std::process::id()));
        std::fs::write(&path, sample).expect("write temp cmudict");
        let loaded = CmuDict::from_path(&path).expect("load uncompressed cmudict");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.len(), 5);
        assert_eq!(loaded.lookup("police"), Some(vec!["p", "ah", "l", "iy", "s"]));

        // Gzip error safety: bad magic, truncated input, corrupted CRC32.
        assert!(inflate_gzip_rfc1952(b"not gzip", 1024).is_err());
        assert!(inflate_gzip_rfc1952(&CMUDICT_GZ[..20], 1024).is_err());
        let mut bad_crc = CMUDICT_GZ.to_vec();
        let last = bad_crc.len() - 5;
        bad_crc[last] ^= 0x01;
        assert!(inflate_gzip_rfc1952(&bad_crc, CMUDICT_MAX_UNCOMPRESSED_BYTES).is_err());

        // Non-ASCII stems whose trailing UTF-8 bytes repeat (e.g. '人' = E4 BA BA)
        // must never panic inside doubled-consonant restoration.
        assert_eq!(lookup_cmudict("人ing"), None);
        assert_eq!(lookup_cmudict("人ed"), None);
        assert_eq!(d.lookup_with_inflections("人ing"), None);
        let inflect = CmuDict::from_text("run R AH1 N\nstop S T AA1 P\n");
        assert_eq!(
            inflect.lookup_with_inflections("running"),
            Some(vec!["r", "ah", "n", "ih", "ng"])
        );
        assert_eq!(
            inflect.lookup_with_inflections("stopped"),
            Some(vec!["s", "t", "aa", "p", "t"])
        );
    }
}
