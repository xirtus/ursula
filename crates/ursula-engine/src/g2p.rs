//! Full 42-phoneme English Grapheme-to-Phoneme (G2P) front-end with:
//! - Exact 42-phoneme inventory matching VOXFLOW1
//! - Rich singing/lyric English lexicon covering sibilants, affricates, dentals,
//!   stops, nasals, liquids, glides, and all vowels/diphthongs
//! - Comprehensive letter-to-sound rule fallback for out-of-vocabulary words
//! - Automatic unstressed function-word schwa (`ax`) reduction (`to, the, and, for, of, in, a`, ...)
//! - Automatic phrase-initial breath (`br`) insertion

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

/// Convert a single English word (case-insensitive, punctuation ignored) into a sequence
/// of canonical 42-phoneme symbols. Automatically applies unstressed function-word schwa
/// (`ax`) reduction for words like `to, the, and, for, of, in, a`.
pub fn word_to_phonemes(raw_word: &str) -> Vec<&'static str> {
    let cleaned: String = raw_word
        .chars()
        .filter(|c| c.is_ascii_alphabetic() || *c == '\'')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if cleaned.is_empty() {
        return Vec::new();
    }

    if let Some(phs) = lookup_lexicon(&cleaned) {
        return phs.to_vec();
    }

    // Handle contractions / possessive `'s`
    if let Some(stem) = cleaned.strip_suffix("'s") {
        if !stem.is_empty() {
            let mut phs = word_to_phonemes(stem);
            if let Some(&last) = phs.last() {
                if matches!(last, "s" | "z" | "sh" | "zh" | "ch" | "jh") {
                    phs.push("ih");
                    phs.push("z");
                } else if phoneme_to_id(last).map(is_unvoiced_id).unwrap_or(false) {
                    phs.push("s");
                } else {
                    phs.push("z");
                }
            }
            return phs;
        }
    }

    // Fallback letter-to-sound rules (strip apostrophes for rule matching)
    let alpha: String = cleaned.chars().filter(|c| c.is_ascii_alphabetic()).collect();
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
