//! Deterministic, clean-room LLM-safe English text normalizer for Ursula speech synthesis.
//!
//! Strictly `std`-only (zero external crates, zero `crate::` dependencies) so this module
//! compiles standalone with `rustc --edition 2021 -D warnings --test`.
//!
//! Design choices:
//! - `St.` expands to `"saint"` (the standard unambiguous prose default, e.g., `St. Louis`,
//!   `St. Patrick`, `St. John`).
//! - 12-hour times expand AM/PM to clean spaced letters (`"a m"` / `"p m"`), e.g.,
//!   `4:30 PM` -> `"four thirty p m"`, `12:00 PM` -> `"twelve p m"`, `09:05` -> `"nine oh five"`.
//! - Cardinal and ordinal conversion covers `0..=999_999_999`. Integers `>= 1_000_000_000`
//!   (and multi-digit integers with leading zeros such as `007` or `02138`) are read
//!   digit-by-digit cleanly without overflow.
//! - Inline Ursula vocal markup is preserved verbatim while surrounding prose is normalized:
//!   `♪`, `♫`, `<sing>` / `<sing ...>` / `</sing>` (case-insensitive), and bracket tags such as
//!   `[whisper]`, `[/whisper]`, `[sigh]`, `[laugh]`, `[breath]`, `[gasp]`, `[cough]`, `[pant]`,
//!   `[hum]`, `[pause=...]`, and general `[ident]` / `[ident=val]` control tags.
//! - Zero panics and zero `.unwrap()`/`.expect()` on arbitrary UTF-8 or arbitrarily large numbers.

/// Normalize English text for speech synthesis while preserving inline Ursula vocal markup.
///
/// Handles inline markup preservation, currency (`$`, `€`, `£`), percentages, decimals,
/// unary negatives, 12/24-hour times, dates (`3 May` / `May 3`), years (`1100..=2099`),
/// ordinals and cardinals (`0..=999_999_999`, digit-by-digit fallback above `10^9 - 1`),
/// common abbreviations/titles (`Dr.`, `Mr.`, `Mrs.`, `Ms.`, `St.`, `Jr.`, `Sr.`, `Prof.`,
/// `vs.`, `etc.`, `e.g.`, `i.e.`), and symbols (`&`, `+`, `@`, `#N`, ellipses, em-dashes).
pub fn normalize_for_speech(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }

    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(input.len() + input.len() / 4);
    let mut i = 0usize;

    while i < len {
        // 1. Inline musical note delimiters (preserved verbatim).
        if input[i..].starts_with('♪') {
            out.push('♪');
            i += '♪'.len_utf8();
            continue;
        }
        if input[i..].starts_with('♫') {
            out.push('♫');
            i += '♫'.len_utf8();
            continue;
        }

        // 2. Inline bracket tags: [whisper], [sigh], [pause=500ms], [/whisper], etc.
        if bytes[i] == b'[' {
            if let Some(end) = match_bracket_tag(input, i) {
                out.push_str(&input[i..end]);
                i = end;
                continue;
            }
        }

        // 3. Inline <sing> / <sing ...> / </sing> tags (case-insensitive, preserved verbatim).
        if bytes[i] == b'<' {
            if let Some(end) = match_sing_tag(input, i) {
                out.push_str(&input[i..end]);
                i = end;
                continue;
            }
        }

        // 4. Horizontal whitespace collapsing (preserve newlines).
        if bytes[i] == b' ' || bytes[i] == b'\t' {
            while i < len && (bytes[i] == b' ' || bytes[i] == b'\t') {
                i += 1;
            }
            if !out.is_empty() && !out.ends_with(' ') && !out.ends_with('\n') {
                out.push(' ');
            }
            continue;
        }
        if bytes[i] == b'\r' || bytes[i] == b'\n' {
            while out.ends_with(' ') {
                out.pop();
            }
            if bytes[i] == b'\r' && i + 1 < len && bytes[i + 1] == b'\n' {
                out.push('\n');
                i += 2;
            } else {
                out.push('\n');
                i += 1;
            }
            continue;
        }

        // 5. Common abbreviations & titles (checked before general words).
        if is_word_start_boundary(input, i) {
            if let Some((expansion, end)) = match_abbreviation(input, i) {
                out.push_str(expansion);
                i = end;
                continue;
            }
        }

        // 6. Dates: Month Day (e.g., "May 3", "May 3rd").
        if is_word_start_boundary(input, i) {
            if let Some((expansion, end)) = match_month_day(input, i) {
                out.push_str(&expansion);
                i = end;
                continue;
            }
        }

        // 7. Dates: Day Month (e.g., "3 May", "3rd May").
        if bytes[i].is_ascii_digit() && is_number_start_boundary(input, i) {
            if let Some((expansion, end)) = match_day_month(input, i) {
                out.push_str(&expansion);
                i = end;
                continue;
            }
        }

        // 8. Negative sign before currency or number (e.g., "-$5", "-7", "-3.14", "-100%").
        if bytes[i] == b'-' && is_unary_minus_boundary(input, i) {
            if i + 1 < len {
                if let Some((currency, sym_len)) = match_currency_symbol(&input[i + 1..]) {
                    let num_start = i + 1 + sym_len;
                    if num_start < len && bytes[num_start].is_ascii_digit() {
                        if let Some((expanded, end)) = parse_currency(input, num_start, currency) {
                            out.push_str("minus ");
                            out.push_str(&expanded);
                            i = end;
                            continue;
                        }
                    }
                } else if bytes[i + 1].is_ascii_digit() {
                    out.push_str("minus ");
                    let (expanded, end) = parse_number_token(input, i + 1);
                    out.push_str(&expanded);
                    i = end;
                    continue;
                }
            }
        }

        // 9. Currency: $5, $12.50, $0.99, €20, £100.
        if let Some((currency, sym_len)) = match_currency_symbol(&input[i..]) {
            let num_start = i + sym_len;
            if num_start < len && bytes[num_start].is_ascii_digit() {
                if let Some((expanded, end)) = parse_currency(input, num_start, currency) {
                    out.push_str(&expanded);
                    i = end;
                    continue;
                }
            }
        }

        // 10. "#<number>" -> "number <cardinal/ordinal>".
        if bytes[i] == b'#' && i + 1 < len && bytes[i + 1].is_ascii_digit() {
            out.push_str("number ");
            let (expanded, end) = parse_number_token(input, i + 1);
            out.push_str(&expanded);
            i = end;
            continue;
        }

        // 11. Times: 4:30 PM, 12:00 PM, 4:05 a.m., 09:05, 14:30.
        if bytes[i].is_ascii_digit() && is_number_start_boundary(input, i) {
            if let Some((expanded, end)) = match_time(input, i) {
                out.push_str(&expanded);
                i = end;
                continue;
            }
        }

        // 12. Numbers: percentages, decimals, ordinals, years, cardinals, huge digit strings.
        if bytes[i].is_ascii_digit() {
            let (expanded, end) = parse_number_token(input, i);
            out.push_str(&expanded);
            i = end;
            continue;
        }

        // 13. Symbols: '&', '+', '@'.
        if let Some(word) = match bytes[i] {
            b'&' => Some("and"),
            b'+' => Some("plus"),
            b'@' => Some("at"),
            _ => None,
        } {
            if needs_leading_symbol_space(&out) {
                out.push(' ');
            }
            out.push_str(word);
            i += 1;
            if needs_trailing_symbol_space(&input[i..]) {
                out.push(' ');
            }
            continue;
        }

        // 14. Ellipses & em-dashes as clean pause cues.
        if input[i..].starts_with("...") {
            out.push_str("...");
            i += 3;
            continue;
        }
        if input[i..].starts_with('…') {
            out.push('…');
            i += '…'.len_utf8();
            continue;
        }
        if input[i..].starts_with('—') {
            if needs_leading_dash_space(&out) {
                out.push(' ');
            }
            out.push('—');
            i += '—'.len_utf8();
            if needs_trailing_dash_space(&input[i..]) {
                out.push(' ');
            }
            continue;
        }

        // 15. Any other valid UTF-8 scalar value passes through untouched.
        if let Some(ch) = input[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    while out.ends_with(' ') {
        out.pop();
    }
    out
}

#[derive(Clone, Copy)]
struct CurrencyInfo {
    singular: &'static str,
    plural: &'static str,
    sub_singular: &'static str,
    sub_plural: &'static str,
}

const USD: CurrencyInfo = CurrencyInfo {
    singular: "dollar",
    plural: "dollars",
    sub_singular: "cent",
    sub_plural: "cents",
};

const EUR: CurrencyInfo = CurrencyInfo {
    singular: "euro",
    plural: "euros",
    sub_singular: "cent",
    sub_plural: "cents",
};

const GBP: CurrencyInfo = CurrencyInfo {
    singular: "pound",
    plural: "pounds",
    sub_singular: "penny",
    sub_plural: "pence",
};

const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

// Order multi-dot abbreviations before single-word abbreviations.
const ABBREVIATIONS: [(&str, &str); 12] = [
    ("e.g.", "for example"),
    ("i.e.", "that is"),
    ("prof.", "professor"),
    ("mrs.", "missus"),
    ("dr.", "doctor"),
    ("mr.", "mister"),
    ("ms.", "miss"),
    ("st.", "saint"),
    ("jr.", "junior"),
    ("sr.", "senior"),
    ("vs.", "versus"),
    ("etc.", "et cetera"),
];

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

const ORDINAL_ONES: [&str; 20] = [
    "zeroth",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
];

const ORDINAL_TENS: [&str; 10] = [
    "",
    "",
    "twentieth",
    "thirtieth",
    "fortieth",
    "fiftieth",
    "sixtieth",
    "seventieth",
    "eightieth",
    "ninetieth",
];

fn match_currency_symbol(s: &str) -> Option<(CurrencyInfo, usize)> {
    if s.starts_with('$') {
        Some((USD, 1))
    } else if s.starts_with('€') {
        Some((EUR, '€'.len_utf8()))
    } else if s.starts_with('£') {
        Some((GBP, '£'.len_utf8()))
    } else {
        None
    }
}

/// Match Ursula-style inline bracket tags: `[whisper]`, `[/whisper]`, `[sigh]`,
/// `[pause=500ms]`, `[mood=tavern rate=0.9]`, etc.
/// Returns the byte index immediately after the closing `]`.
fn match_bracket_tag(input: &str, start: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    if bytes.get(start) != Some(&b'[') {
        return None;
    }
    let mut p = start + 1;
    let max_end = bytes.len().min(start + 128);
    if p >= max_end {
        return None;
    }
    if bytes[p] == b'/' {
        p += 1;
        if p >= max_end {
            return None;
        }
    }
    if !bytes[p].is_ascii_alphabetic() {
        return None;
    }
    while p < max_end && (bytes[p].is_ascii_alphanumeric() || bytes[p] == b'_' || bytes[p] == b'-') {
        p += 1;
    }
    if p >= max_end {
        return None;
    }
    if bytes[p] == b']' {
        return Some(p + 1);
    }
    if bytes[p] != b'=' && bytes[p] != b' ' && bytes[p] != b'\t' {
        return None;
    }

    // If preceded by space, require key=value attributes so prose like `[see p. 5]` is normalized.
    if bytes[p] == b' ' || bytes[p] == b'\t' {
        while p < max_end && (bytes[p] == b' ' || bytes[p] == b'\t') {
            p += 1;
        }
        if p >= max_end {
            return None;
        }
        if bytes[p] == b']' {
            return Some(p + 1);
        }
        // Require at least one `=` in the remaining attribute list.
        let mut scan = p;
        let mut has_eq = false;
        while scan < max_end && bytes[scan] != b']' {
            let b = bytes[scan];
            if b == b'[' || b == b'\n' || b == b'\r' {
                return None;
            }
            if b == b'=' {
                has_eq = true;
            }
            scan += 1;
        }
        if scan < max_end && bytes[scan] == b']' && has_eq {
            return Some(scan + 1);
        }
        return None;
    }

    // `[name=value...]` form.
    while p < max_end && bytes[p] != b']' {
        let b = bytes[p];
        if b == b'[' || b == b'\n' || b == b'\r' {
            return None;
        }
        p += 1;
    }
    if p < max_end && bytes[p] == b']' {
        Some(p + 1)
    } else {
        None
    }
}

/// Match `<sing>`, `<sing ...>`, or `</sing>` (case-insensitive).
fn match_sing_tag(input: &str, start: usize) -> Option<usize> {
    let rest = input.get(start..)?;
    let bytes = rest.as_bytes();
    if bytes.first() != Some(&b'<') {
        return None;
    }
    let mut p = 1usize;
    let is_closing = bytes.get(p) == Some(&b'/');
    if is_closing {
        p += 1;
    }
    let kw = bytes.get(p..p + 4)?;
    if !kw.eq_ignore_ascii_case(b"sing") {
        return None;
    }
    p += 4;
    let max_end = bytes.len().min(128);
    if is_closing {
        while p < max_end && (bytes[p] == b' ' || bytes[p] == b'\t') {
            p += 1;
        }
        return if bytes.get(p) == Some(&b'>') {
            Some(start + p + 1)
        } else {
            None
        };
    }

    if let Some(&next) = bytes.get(p) {
        if next == b'>' {
            return Some(start + p + 1);
        }
        if next != b' ' && next != b'\t' && next != b'/' {
            return None;
        }
    } else {
        return None;
    }

    while p < max_end && bytes[p] != b'>' {
        let b = bytes[p];
        if b == b'<' || b == b'\n' || b == b'\r' {
            return None;
        }
        p += 1;
    }
    if p < max_end && bytes[p] == b'>' {
        Some(start + p + 1)
    } else {
        None
    }
}

fn is_word_start_boundary(input: &str, i: usize) -> bool {
    if i == 0 {
        return true;
    }
    match input[..i].chars().next_back() {
        Some(ch) => !ch.is_ascii_alphanumeric() && ch != '.',
        None => true,
    }
}

fn is_number_start_boundary(input: &str, i: usize) -> bool {
    if i == 0 {
        return true;
    }
    match input[..i].chars().next_back() {
        Some(ch) => {
            !ch.is_ascii_alphanumeric()
                && !matches!(ch, '.' | ',' | '$' | '€' | '£' | '#' | ':')
        }
        None => true,
    }
}

fn is_unary_minus_boundary(input: &str, i: usize) -> bool {
    if i == 0 {
        return true;
    }
    match input[..i].chars().next_back() {
        Some(ch) => !ch.is_ascii_alphanumeric() && ch != ')' && ch != ']',
        None => true,
    }
}

fn match_abbreviation(input: &str, start: usize) -> Option<(&'static str, usize)> {
    let rest = input.get(start..)?;
    let rest_bytes = rest.as_bytes();
    for &(abbr, expansion) in &ABBREVIATIONS {
        let abbr_bytes = abbr.as_bytes();
        if rest_bytes.len() < abbr_bytes.len() {
            continue;
        }
        if !rest_bytes[..abbr_bytes.len()].eq_ignore_ascii_case(abbr_bytes) {
            continue;
        }
        let after = start + abbr_bytes.len();
        if let Some(next_ch) = input.get(after..).and_then(|s| s.chars().next()) {
            if next_ch.is_ascii_alphanumeric() {
                continue;
            }
        }
        return Some((expansion, after));
    }
    None
}

fn match_month(input: &str, start: usize) -> Option<(&'static str, usize)> {
    let rest = input.get(start..)?;
    let rest_bytes = rest.as_bytes();
    for &month in &MONTHS {
        let mb = month.as_bytes();
        if rest_bytes.len() < mb.len() {
            continue;
        }
        if !rest_bytes[..mb.len()].eq_ignore_ascii_case(mb) {
            continue;
        }
        let after = start + mb.len();
        if let Some(next_ch) = input.get(after..).and_then(|s| s.chars().next()) {
            if next_ch.is_ascii_alphanumeric() {
                continue;
            }
        }
        return Some((month, after));
    }
    None
}

/// Match `May 3` or `May 3rd` -> `"may third"`.
fn match_month_day(input: &str, start: usize) -> Option<(String, usize)> {
    let (month, after_month) = match_month(input, start)?;
    let bytes = input.as_bytes();
    let mut p = after_month;
    let mut saw_space = false;
    while p < bytes.len() && (bytes[p] == b' ' || bytes[p] == b'\t') {
        saw_space = true;
        p += 1;
    }
    if !saw_space || p >= bytes.len() || !bytes[p].is_ascii_digit() {
        return None;
    }

    let day_start = p;
    while p < bytes.len() && bytes[p].is_ascii_digit() {
        p += 1;
    }
    let day_str = &input[day_start..p];
    if day_str.len() > 2 {
        return None;
    }
    let day: u32 = day_str.parse().ok()?;
    if !(1..=31).contains(&day) {
        return None;
    }

    // Consume optional valid ordinal suffix (`st`, `nd`, `rd`, `th`).
    let after_day = match_ordinal_suffix(input, p, day).unwrap_or(p);

    // Reject if this number is actually part of a larger token (e.g., `May 3.5`, `May 3,000`, `May 3%`, `May 4:30`).
    if let Some(next) = bytes.get(after_day).copied() {
        if next.is_ascii_alphanumeric() || next == b'%' {
            return None;
        }
        if next == b'.' || next == b',' || next == b':' {
            if let Some(after_punct) = bytes.get(after_day + 1).copied() {
                if after_punct.is_ascii_digit() {
                    return None;
                }
            }
        }
    }

    let ord = number_to_ordinal(day)?;
    Some((format!("{month} {ord}"), after_day))
}

/// Match `3 May` or `3rd May` -> `"the third of may"`.
fn match_day_month(input: &str, start: usize) -> Option<(String, usize)> {
    let bytes = input.as_bytes();
    let mut p = start;
    while p < bytes.len() && bytes[p].is_ascii_digit() {
        p += 1;
    }
    let day_str = &input[start..p];
    if day_str.is_empty() || day_str.len() > 2 {
        return None;
    }
    let day: u32 = day_str.parse().ok()?;
    if !(1..=31).contains(&day) {
        return None;
    }
    let after_day = match_ordinal_suffix(input, p, day).unwrap_or(p);
    let mut q = after_day;
    let mut saw_space = false;
    while q < bytes.len() && (bytes[q] == b' ' || bytes[q] == b'\t') {
        saw_space = true;
        q += 1;
    }
    if !saw_space {
        return None;
    }
    let (month, after_month) = match_month(input, q)?;
    let ord = number_to_ordinal(day)?;
    Some((format!("the {ord} of {month}"), after_month))
}

/// Match `4:30 PM`, `12:00 PM`, `4:05 a.m.`, `09:05`, `14:30`, `4:30:05`.
fn match_time(input: &str, start: usize) -> Option<(String, usize)> {
    let bytes = input.as_bytes();
    let mut p = start;
    while p < bytes.len() && bytes[p].is_ascii_digit() {
        p += 1;
    }
    let hour_str = &input[start..p];
    if hour_str.is_empty() || hour_str.len() > 2 {
        return None;
    }
    if bytes.get(p) != Some(&b':') {
        return None;
    }
    let hour: u32 = hour_str.parse().ok()?;
    if hour > 23 {
        return None;
    }
    p += 1;

    // Require exactly two minute digits.
    let min_start = p;
    while p < bytes.len() && bytes[p].is_ascii_digit() {
        p += 1;
    }
    if p - min_start != 2 {
        return None;
    }
    let min: u32 = input[min_start..p].parse().ok()?;
    if min > 59 {
        return None;
    }

    // Optional `:SS` seconds.
    let mut sec: Option<u32> = None;
    if bytes.get(p) == Some(&b':') {
        let s_start = p + 1;
        let mut s_end = s_start;
        while s_end < bytes.len() && bytes[s_end].is_ascii_digit() {
            s_end += 1;
        }
        if s_end - s_start == 2 {
            let parsed_sec: u32 = input[s_start..s_end].parse().ok()?;
            if parsed_sec <= 59 {
                sec = Some(parsed_sec);
                p = s_end;
            } else {
                return None;
            }
        } else {
            return None;
        }
    }

    // Optional AM / PM / a.m. / p.m. meridiem suffix.
    let mut q = p;
    while q < bytes.len() && (bytes[q] == b' ' || bytes[q] == b'\t') {
        q += 1;
    }
    let mut meridiem: Option<&'static str> = None;
    if let Some((m, m_end)) = match_meridiem(input, q) {
        if (1..=12).contains(&hour) {
            meridiem = Some(m);
            p = m_end;
        }
    }

    let mut out = String::new();
    out.push_str(&number_to_cardinal(hour));

    if min == 0 && sec.is_none() {
        if meridiem.is_none() {
            if hour == 0 {
                out.push_str(" zero");
            } else if hour_str.starts_with('0') || hour >= 13 {
                out.push_str(" hundred");
            } else {
                out.push_str(" o'clock");
            }
        }
    } else if min < 10 {
        out.push_str(" oh ");
        out.push_str(ONES[min as usize]);
    } else {
        out.push(' ');
        out.push_str(&number_to_cardinal(min));
    }

    if let Some(s) = sec {
        if s < 10 {
            out.push_str(" oh ");
            out.push_str(ONES[s as usize]);
        } else {
            out.push(' ');
            out.push_str(&number_to_cardinal(s));
        }
    }

    if let Some(m) = meridiem {
        out.push(' ');
        out.push_str(m);
    }

    Some((out, p))
}

fn match_meridiem(input: &str, start: usize) -> Option<(&'static str, usize)> {
    let rest = input.get(start..)?;
    let rb = rest.as_bytes();
    const PATTERNS: [(&[u8], &str); 4] = [
        (b"a.m.", "a m"),
        (b"p.m.", "p m"),
        (b"am", "a m"),
        (b"pm", "p m"),
    ];
    for &(pat, out) in &PATTERNS {
        if rb.len() >= pat.len() && rb[..pat.len()].eq_ignore_ascii_case(pat) {
            let after = start + pat.len();
            if let Some(next_ch) = input.get(after..).and_then(|s| s.chars().next()) {
                if next_ch.is_ascii_alphanumeric() {
                    continue;
                }
            }
            return Some((out, after));
        }
    }
    None
}

/// Parse an integer span with optional valid comma thousands grouping (e.g., `1,250,000`).
/// Returns `(raw_digits_only, has_commas, end_index)`.
fn read_integer_with_commas(input: &str, start: usize) -> (String, bool, usize) {
    let bytes = input.as_bytes();
    let mut digits = String::new();
    let mut has_commas = false;
    let mut p = start;

    while p < bytes.len() && bytes[p].is_ascii_digit() {
        digits.push(bytes[p] as char);
        p += 1;
    }

    // Consume `,DDD` groups only when followed by non-digit (valid thousands separator).
    while p + 4 <= bytes.len()
        && bytes[p] == b','
        && bytes[p + 1].is_ascii_digit()
        && bytes[p + 2].is_ascii_digit()
        && bytes[p + 3].is_ascii_digit()
        && !bytes.get(p + 4).copied().unwrap_or(0).is_ascii_digit()
    {
        has_commas = true;
        digits.push(bytes[p + 1] as char);
        digits.push(bytes[p + 2] as char);
        digits.push(bytes[p + 3] as char);
        p += 4;
    }

    (digits, has_commas, p)
}

fn parse_currency(input: &str, num_start: usize, info: CurrencyInfo) -> Option<(String, usize)> {
    let bytes = input.as_bytes();
    let (int_digits, _has_commas, mut end) = read_integer_with_commas(input, num_start);
    if int_digits.is_empty() {
        return None;
    }

    let mut frac_digits: Option<&str> = None;
    if bytes.get(end) == Some(&b'.') {
        let f_start = end + 1;
        let mut f_end = f_start;
        while f_end < bytes.len() && bytes[f_end].is_ascii_digit() {
            f_end += 1;
        }
        if f_end > f_start {
            frac_digits = Some(&input[f_start..f_end]);
            end = f_end;
        }
    }

    // More than 2 fractional digits -> read verbatim decimal form without losing precision.
    if let Some(frac) = frac_digits {
        if frac.len() > 2 {
            let int_words = digits_to_cardinal_or_spell(&int_digits);
            let frac_words = spell_digits(frac);
            let is_one = is_exact_one(&int_digits) && frac.bytes().all(|b| b == b'0');
            let unit = if is_one { info.singular } else { info.plural };
            return Some((format!("{int_words} point {frac_words} {unit}"), end));
        }
    }

    let cents: u32 = match frac_digits {
        None => 0,
        Some(f) if f.len() == 1 => {
            let d = f.as_bytes()[0].saturating_sub(b'0') as u32;
            d * 10
        }
        Some(f) => f.parse().unwrap_or(0),
    };

    let int_trimmed = strip_leading_zeros(&int_digits);
    let int_is_zero = int_trimmed == "0";
    let int_is_one = int_trimmed == "1";

    if int_is_zero && cents > 0 {
        let sub_unit = if cents == 1 {
            info.sub_singular
        } else {
            info.sub_plural
        };
        return Some((format!("{} {sub_unit}", number_to_cardinal(cents)), end));
    }

    let major_words = digits_to_cardinal_or_spell(&int_digits);
    let major_unit = if int_is_one {
        info.singular
    } else {
        info.plural
    };

    if cents == 0 {
        Some((format!("{major_words} {major_unit}"), end))
    } else {
        let sub_unit = if cents == 1 {
            info.sub_singular
        } else {
            info.sub_plural
        };
        Some((
            format!(
                "{major_words} {major_unit} and {} {sub_unit}",
                number_to_cardinal(cents)
            ),
            end,
        ))
    }
}

fn parse_number_token(input: &str, start: usize) -> (String, usize) {
    let bytes = input.as_bytes();
    let (int_digits, has_commas, mut p) = read_integer_with_commas(input, start);

    // Optional decimal fractional part.
    let mut frac_digits: Option<&str> = None;
    if bytes.get(p) == Some(&b'.') {
        let f_start = p + 1;
        let mut f_end = f_start;
        while f_end < bytes.len() && bytes[f_end].is_ascii_digit() {
            f_end += 1;
        }
        if f_end > f_start {
            frac_digits = Some(&input[f_start..f_end]);
            p = f_end;
        }
    }

    // Percentage suffix `%`.
    if bytes.get(p) == Some(&b'%') {
        p += 1;
        let mut out = if let Some(frac) = frac_digits {
            format!(
                "{} point {} percent",
                digits_to_cardinal_or_spell(&int_digits),
                spell_digits(frac)
            )
        } else {
            format!("{} percent", digits_to_cardinal_or_spell(&int_digits))
        };
        if let Some(next_ch) = input.get(p..).and_then(|s| s.chars().next()) {
            if next_ch.is_ascii_alphanumeric() {
                out.push(' ');
            }
        }
        return (out, p);
    }

    // Decimal number (no `%`).
    if let Some(frac) = frac_digits {
        let out = format!(
            "{} point {}",
            digits_to_cardinal_or_spell(&int_digits),
            spell_digits(frac)
        );
        return (out, p);
    }

    // Check valid ordinal suffix (`1st`, `2nd`, `3rd`, `21st`, `100th`, `1,000th`).
    let trimmed = strip_leading_zeros(&int_digits);
    if trimmed.len() <= 9 {
        if let Ok(val) = trimmed.parse::<u32>() {
            if let Some(ord_end) = match_ordinal_suffix(input, p, val) {
                if let Some(ord) = number_to_ordinal(val) {
                    return (ord, ord_end);
                }
            }

            // Leading-zero multi-digit integer (e.g. `007`, `02138`) -> spell digits verbatim.
            if !has_commas && int_digits.len() > 1 && int_digits.starts_with('0') {
                return (spell_digits(&int_digits), p);
            }

            // Standalone 4-digit year heuristic (`1100..=2099`), no commas, not preceded by `#`.
            let preceded_by_hash = start > 0 && bytes.get(start - 1) == Some(&b'#');
            if !has_commas
                && !preceded_by_hash
                && int_digits.len() == 4
                && (1100..=2099).contains(&val)
            {
                return (year_to_words(val), p);
            }

            return (number_to_cardinal(val), p);
        }
    }

    // Huge integer (>= 10^9): spell digit-by-digit cleanly; preserve ordinal suffix if present.
    let mut out = spell_digits(&int_digits);
    if let Some(suffix_end) = match_any_ordinal_suffix(input, p) {
        out.push_str(&input[p..suffix_end]);
        return (out, suffix_end);
    }
    (out, p)
}

fn match_ordinal_suffix(input: &str, start: usize, val: u32) -> Option<usize> {
    let rest = input.get(start..)?;
    if rest.len() < 2 {
        return None;
    }
    let sfx = &rest.as_bytes()[..2];
    let expected: &[u8] = match (val % 100, val % 10) {
        (11..=13, _) => b"th",
        (_, 1) => b"st",
        (_, 2) => b"nd",
        (_, 3) => b"rd",
        _ => b"th",
    };
    if !sfx.eq_ignore_ascii_case(expected) {
        return None;
    }
    let after = start + 2;
    if let Some(next_ch) = input.get(after..).and_then(|s| s.chars().next()) {
        if next_ch.is_ascii_alphanumeric() {
            return None;
        }
    }
    Some(after)
}

fn match_any_ordinal_suffix(input: &str, start: usize) -> Option<usize> {
    let rest = input.get(start..)?;
    if rest.len() < 2 {
        return None;
    }
    let sfx = &rest.as_bytes()[..2];
    if !sfx.eq_ignore_ascii_case(b"st")
        && !sfx.eq_ignore_ascii_case(b"nd")
        && !sfx.eq_ignore_ascii_case(b"rd")
        && !sfx.eq_ignore_ascii_case(b"th")
    {
        return None;
    }
    let after = start + 2;
    if let Some(next_ch) = input.get(after..).and_then(|s| s.chars().next()) {
        if next_ch.is_ascii_alphanumeric() {
            return None;
        }
    }
    Some(after)
}

fn strip_leading_zeros(digits: &str) -> &str {
    let trimmed = digits.trim_start_matches('0');
    if trimmed.is_empty() {
        "0"
    } else {
        trimmed
    }
}

fn is_exact_one(digits: &str) -> bool {
    strip_leading_zeros(digits) == "1"
}

fn digits_to_cardinal_or_spell(digits: &str) -> String {
    let trimmed = strip_leading_zeros(digits);
    if trimmed.len() <= 9 {
        if let Ok(val) = trimmed.parse::<u32>() {
            return number_to_cardinal(val);
        }
    }
    spell_digits(digits)
}

fn spell_digits(digits: &str) -> String {
    let mut out = String::with_capacity(digits.len() * 6);
    for (idx, b) in digits.bytes().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let d = b.wrapping_sub(b'0') as usize;
        if d <= 9 {
            out.push_str(ONES[d]);
        }
    }
    out
}

fn year_to_words(year: u32) -> String {
    if year == 2000 {
        return "two thousand".to_string();
    }
    if (2001..=2009).contains(&year) {
        return format!("two thousand {}", ONES[(year - 2000) as usize]);
    }
    if (2010..=2099).contains(&year) {
        return format!("twenty {}", under_hundred(year - 2000));
    }
    let hi = year / 100;
    let lo = year % 100;
    if lo == 0 {
        format!("{} hundred", under_hundred(hi))
    } else if lo < 10 {
        format!("{} oh {}", under_hundred(hi), ONES[lo as usize])
    } else {
        format!("{} {}", under_hundred(hi), under_hundred(lo))
    }
}

fn under_hundred(n: u32) -> String {
    if n < 20 {
        ONES[n as usize].to_string()
    } else {
        let t = (n / 10) as usize;
        let o = (n % 10) as usize;
        if o == 0 {
            TENS[t].to_string()
        } else {
            format!("{} {}", TENS[t], ONES[o])
        }
    }
}

fn under_thousand(n: u32) -> String {
    let h = n / 100;
    let r = n % 100;
    if h == 0 {
        under_hundred(r)
    } else if r == 0 {
        format!("{} hundred", ONES[h as usize])
    } else {
        format!("{} hundred {}", ONES[h as usize], under_hundred(r))
    }
}

/// Convert `0..=999_999_999` to lowercase English cardinal words.
fn number_to_cardinal(n: u32) -> String {
    if n == 0 {
        return "zero".to_string();
    }
    if n > 999_999_999 {
        return spell_digits(&n.to_string());
    }

    let mut parts: Vec<String> = Vec::with_capacity(6);
    let millions = n / 1_000_000;
    let rem_after_m = n % 1_000_000;
    let thousands = rem_after_m / 1_000;
    let rest = rem_after_m % 1_000;

    if millions > 0 {
        parts.push(under_thousand(millions));
        parts.push("million".to_string());
    }
    if thousands > 0 {
        parts.push(under_thousand(thousands));
        parts.push("thousand".to_string());
    }
    if rest > 0 {
        parts.push(under_thousand(rest));
    }

    parts.join(" ")
}

/// Convert `0..=999_999_999` to lowercase English ordinal words.
fn number_to_ordinal(n: u32) -> Option<String> {
    if n > 999_999_999 {
        return None;
    }
    if n < 20 {
        return Some(ORDINAL_ONES[n as usize].to_string());
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let o = (n % 10) as usize;
        return Some(if o == 0 {
            ORDINAL_TENS[t].to_string()
        } else {
            format!("{} {}", TENS[t], ORDINAL_ONES[o])
        });
    }
    if n % 1_000_000 == 0 {
        return Some(format!("{}th", number_to_cardinal(n)));
    }
    if n % 1_000 == 0 {
        return Some(format!("{}th", number_to_cardinal(n)));
    }
    if n % 100 == 0 {
        return Some(format!("{}th", number_to_cardinal(n)));
    }

    // Inflect only the last non-zero `1..=99` component.
    let head = (n / 100) * 100;
    let tail = n % 100;
    let tail_ord = number_to_ordinal(tail)?;
    Some(format!("{} {tail_ord}", number_to_cardinal(head)))
}

fn needs_leading_symbol_space(out: &str) -> bool {
    match out.chars().next_back() {
        Some(ch) => !ch.is_whitespace() && !matches!(ch, '(' | '[' | '{' | '"' | '\'' | '♪' | '♫' | '>'),
        None => false,
    }
}

fn needs_trailing_symbol_space(rest: &str) -> bool {
    match rest.chars().next() {
        Some(ch) => {
            !ch.is_whitespace()
                && !matches!(
                    ch,
                    ',' | '.' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '"' | '\'' | '♪' | '♫' | '<'
                )
        }
        None => false,
    }
}

fn needs_leading_dash_space(out: &str) -> bool {
    match out.chars().next_back() {
        Some(ch) => !ch.is_whitespace() && !matches!(ch, '(' | '[' | '{' | '"' | '\'' | '♪' | '♫' | '>'),
        None => false,
    }
}

fn needs_trailing_dash_space(rest: &str) -> bool {
    match rest.chars().next() {
        Some(ch) => {
            !ch.is_whitespace()
                && !matches!(
                    ch,
                    ',' | '.' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '"' | '\'' | '♪' | '♫' | '<'
                )
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::normalize_for_speech;

    #[test]
    fn inline_markup_preserved() {
        assert_eq!(normalize_for_speech("♪ 100% free ♪"), "♪ one hundred percent free ♪");
        assert_eq!(normalize_for_speech("♫ $5 song ♫"), "♫ five dollars song ♫");
        assert_eq!(normalize_for_speech("♪$5♪"), "♪five dollars♪");
        assert_eq!(normalize_for_speech("[whisper] hello [/whisper]"), "[whisper] hello [/whisper]");
        assert_eq!(normalize_for_speech("[sigh] I paid $5."), "[sigh] I paid five dollars.");
        assert_eq!(normalize_for_speech("[laugh] 100%"), "[laugh] one hundred percent");
        assert_eq!(normalize_for_speech("[breath] Dr. Vance"), "[breath] doctor Vance");
        assert_eq!(normalize_for_speech("[pause=500ms] 3 May"), "[pause=500ms] the third of may");
        assert_eq!(normalize_for_speech("[pause=1.5s] wait"), "[pause=1.5s] wait");
        assert_eq!(
            normalize_for_speech("[mood=tavern rate=0.9] $12.50"),
            "[mood=tavern rate=0.9] twelve dollars and fifty cents"
        );
        assert_eq!(
            normalize_for_speech("<sing>I have $5</sing>"),
            "<sing>I have five dollars</sing>"
        );
        assert_eq!(
            normalize_for_speech("<SING mood=\"lullaby\">100% love</SING>"),
            "<SING mood=\"lullaby\">one hundred percent love</SING>"
        );
        // Unclosed tags fail safely without panicking.
        assert_eq!(normalize_for_speech("[sigh"), "[sigh");
        assert_eq!(normalize_for_speech("<sing"), "<sing");
        // Bracketed prose is normalized rather than swallowed as a tag.
        assert_eq!(normalize_for_speech("[see Dr. Vance at 4:30 PM]"), "[see doctor Vance at four thirty p m]");
    }

    #[test]
    fn currency_normalization() {
        assert_eq!(normalize_for_speech("$5"), "five dollars");
        assert_eq!(normalize_for_speech("$1"), "one dollar");
        assert_eq!(normalize_for_speech("$0"), "zero dollars");
        assert_eq!(normalize_for_speech("$12.50"), "twelve dollars and fifty cents");
        assert_eq!(normalize_for_speech("$1.01"), "one dollar and one cent");
        assert_eq!(normalize_for_speech("$0.99"), "ninety nine cents");
        assert_eq!(normalize_for_speech("$0.01"), "one cent");
        assert_eq!(normalize_for_speech("$0.00"), "zero dollars");
        assert_eq!(normalize_for_speech("€20"), "twenty euros");
        assert_eq!(normalize_for_speech("€1"), "one euro");
        assert_eq!(normalize_for_speech("£100"), "one hundred pounds");
        assert_eq!(normalize_for_speech("£1"), "one pound");
        assert_eq!(normalize_for_speech("£0.50"), "fifty pence");
        assert_eq!(normalize_for_speech("£0.01"), "one penny");
        assert_eq!(normalize_for_speech("£1.01"), "one pound and one penny");
        assert_eq!(normalize_for_speech("$1,250.50"), "one thousand two hundred fifty dollars and fifty cents");
        assert_eq!(normalize_for_speech("-$5"), "minus five dollars");
        assert_eq!(normalize_for_speech("It costs $5."), "It costs five dollars.");
        assert_eq!(normalize_for_speech("$12.5"), "twelve dollars and fifty cents");
        // Shell variable / bare currency symbol left intact.
        assert_eq!(normalize_for_speech("$HOME"), "$HOME");
    }

    #[test]
    fn percentages_decimals_negatives() {
        assert_eq!(normalize_for_speech("100%"), "one hundred percent");
        assert_eq!(normalize_for_speech("0.5%"), "zero point five percent");
        assert_eq!(normalize_for_speech("3.14"), "three point one four");
        assert_eq!(normalize_for_speech("-7"), "minus seven");
        assert_eq!(normalize_for_speech("-3.14%"), "minus three point one four percent");
        assert_eq!(normalize_for_speech("(-12)"), "(minus twelve)");
        assert_eq!(normalize_for_speech("0.005"), "zero point zero zero five");
        assert_eq!(normalize_for_speech("-0.5"), "minus zero point five");
        assert_eq!(normalize_for_speech("F-16"), "F-sixteen");
        assert_eq!(normalize_for_speech("2020-2026"), "twenty twenty-twenty twenty six");
    }

    #[test]
    fn times_normalization() {
        assert_eq!(normalize_for_speech("4:30 PM"), "four thirty p m");
        assert_eq!(normalize_for_speech("4:30PM"), "four thirty p m");
        assert_eq!(normalize_for_speech("4:30 pm"), "four thirty p m");
        assert_eq!(normalize_for_speech("4:30 p.m."), "four thirty p m");
        assert_eq!(normalize_for_speech("4:05 a.m."), "four oh five a m");
        assert_eq!(normalize_for_speech("12:00 PM"), "twelve p m");
        assert_eq!(normalize_for_speech("12:00 AM"), "twelve a m");
        assert_eq!(normalize_for_speech("09:05"), "nine oh five");
        assert_eq!(normalize_for_speech("14:30"), "fourteen thirty");
        assert_eq!(normalize_for_speech("00:05"), "zero oh five");
        assert_eq!(normalize_for_speech("00:00"), "zero zero");
        assert_eq!(normalize_for_speech("14:00"), "fourteen hundred");
        assert_eq!(normalize_for_speech("9:00"), "nine o'clock");
        assert_eq!(normalize_for_speech("09:00"), "nine hundred");
        assert_eq!(normalize_for_speech("4:30:05 PM"), "four thirty oh five p m");
        // Ratios with single-digit right side are not misparsed as times.
        assert_eq!(normalize_for_speech("3:1"), "three:one");
    }

    #[test]
    fn dates_and_years() {
        assert_eq!(normalize_for_speech("3 May"), "the third of may");
        assert_eq!(normalize_for_speech("May 3"), "may third");
        assert_eq!(normalize_for_speech("3rd May"), "the third of may");
        assert_eq!(normalize_for_speech("May 3rd"), "may third");
        assert_eq!(normalize_for_speech("May 3, 2026"), "may third, twenty twenty six");
        assert_eq!(normalize_for_speech("3 May 2026"), "the third of may twenty twenty six");
        assert_eq!(normalize_for_speech("1994"), "nineteen ninety four");
        assert_eq!(normalize_for_speech("2000"), "two thousand");
        assert_eq!(normalize_for_speech("2005"), "two thousand five");
        assert_eq!(normalize_for_speech("2026"), "twenty twenty six");
        assert_eq!(normalize_for_speech("1900"), "nineteen hundred");
        assert_eq!(normalize_for_speech("1905"), "nineteen oh five");
        assert_eq!(normalize_for_speech("1,994"), "one thousand nine hundred ninety four");
        assert_eq!(normalize_for_speech("May 4:30 PM"), "May four thirty p m");
        assert_eq!(normalize_for_speech("3 Maybe"), "three Maybe");
    }

    #[test]
    fn ordinals_and_cardinals() {
        assert_eq!(normalize_for_speech("0"), "zero");
        assert_eq!(normalize_for_speech("42"), "forty two");
        assert_eq!(normalize_for_speech("1,250"), "one thousand two hundred fifty");
        assert_eq!(normalize_for_speech("1st"), "first");
        assert_eq!(normalize_for_speech("2nd"), "second");
        assert_eq!(normalize_for_speech("3rd"), "third");
        assert_eq!(normalize_for_speech("11th"), "eleventh");
        assert_eq!(normalize_for_speech("12th"), "twelfth");
        assert_eq!(normalize_for_speech("13th"), "thirteenth");
        assert_eq!(normalize_for_speech("21st"), "twenty first");
        assert_eq!(normalize_for_speech("22nd"), "twenty second");
        assert_eq!(normalize_for_speech("23rd"), "twenty third");
        assert_eq!(normalize_for_speech("100th"), "one hundredth");
        assert_eq!(normalize_for_speech("101st"), "one hundred first");
        assert_eq!(normalize_for_speech("1,000th"), "one thousandth");
        assert_eq!(normalize_for_speech("1,000,000th"), "one millionth");
        assert_eq!(
            normalize_for_speech("999999999"),
            "nine hundred ninety nine million nine hundred ninety nine thousand nine hundred ninety nine"
        );
        assert_eq!(
            normalize_for_speech("1000000000"),
            "one zero zero zero zero zero zero zero zero zero"
        );
        assert_eq!(normalize_for_speech("007"), "zero zero seven");
    }

    #[test]
    fn abbreviations_and_titles() {
        assert_eq!(normalize_for_speech("Dr. Vance"), "doctor Vance");
        assert_eq!(normalize_for_speech("Mr. Smith"), "mister Smith");
        assert_eq!(normalize_for_speech("Mrs. Smith"), "missus Smith");
        assert_eq!(normalize_for_speech("Ms. Park"), "miss Park");
        assert_eq!(normalize_for_speech("St. Louis"), "saint Louis");
        assert_eq!(normalize_for_speech("John Jr."), "John junior");
        assert_eq!(normalize_for_speech("John Sr."), "John senior");
        assert_eq!(normalize_for_speech("cats vs. dogs"), "cats versus dogs");
        assert_eq!(normalize_for_speech("apples, etc."), "apples, et cetera");
        assert_eq!(normalize_for_speech("e.g. apples"), "for example apples");
        assert_eq!(normalize_for_speech("i.e. now"), "that is now");
        assert_eq!(normalize_for_speech("Prof. Jones"), "professor Jones");
        assert_eq!(normalize_for_speech("dr.com"), "dr.com");
    }

    #[test]
    fn symbols_punctuation_unicode_and_mixed() {
        assert_eq!(normalize_for_speech(""), "");
        assert_eq!(normalize_for_speech("   \t  "), "");
        assert_eq!(normalize_for_speech("rock & roll"), "rock and roll");
        assert_eq!(normalize_for_speech("A&B"), "A and B");
        assert_eq!(normalize_for_speech("2+2"), "two plus two");
        assert_eq!(normalize_for_speech("user@example.com"), "user at example.com");
        assert_eq!(normalize_for_speech("#5"), "number five");
        assert_eq!(normalize_for_speech("#1,250"), "number one thousand two hundred fifty");
        assert_eq!(normalize_for_speech("#hashtag"), "#hashtag");
        assert_eq!(normalize_for_speech("Wait... what—really?"), "Wait... what — really?");
        assert_eq!(normalize_for_speech("Wait… yes"), "Wait… yes");
        assert_eq!(normalize_for_speech("café naïve 日本語 🚀"), "café naïve 日本語 🚀");
        assert_eq!(
            normalize_for_speech("[sigh] $5.50 on 3 May at 4:30 PM, Dr. Vance!"),
            "[sigh] five dollars and fifty cents on the third of may at four thirty p m, doctor Vance!"
        );
        assert_eq!(
            normalize_for_speech("123456789012345678901234567890"),
            "one two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero"
        );
    }
}
