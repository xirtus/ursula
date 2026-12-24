//! Clean-room, zero-dependency RFC 8259 JSON parser and deterministic serializer.
//!
//! Security invariants:
//! - Hard recursion depth cap (`MAX_JSON_DEPTH = 64`) prevents stack overflow on malicious input.
//! - Strict UTF-8 validation and RFC 8259 escape/surrogate-pair decoding (rejects lone surrogates
//!   and unescaped control characters `0x00..=0x1F`).
//! - Zero `unwrap()` / `expect()` on untrusted input; all parse errors return `Err(String)`.
//! - Deterministic sorted-key serialization in both compact and pretty modes.

/// Maximum nesting depth permitted for JSON arrays and objects.
pub const MAX_JSON_DEPTH: usize = 64;

/// Maximum input size rejected only if caller chooses; default parser handles any `&str` bounded
/// by recursion depth and exact RFC 8259 grammar.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

impl Value {
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Number(n) if n.is_finite() && n.fract() == 0.0 => {
                if *n >= (i64::MIN as f64) && *n < 9_223_372_036_854_775_808.0 {
                    Some(*n as i64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Number(n) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 => {
                if *n < 18_446_744_073_709_551_616.0 {
                    Some(*n as u64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, Value)]> {
        match self {
            Value::Object(o) => Some(o.as_slice()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        match self {
            Value::Object(entries) => entries
                .iter_mut()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v),
            _ => None,
        }
    }

    /// Inserts or replaces `key` in a JSON object. Returns `true` if `self` was an object.
    pub fn set(&mut self, key: impl Into<String>, value: Value) -> bool {
        let key = key.into();
        match self {
            Value::Object(entries) => {
                if let Some((_, slot)) = entries.iter_mut().find(|(k, _)| k == &key) {
                    *slot = value;
                } else {
                    entries.push((key, value));
                }
                true
            }
            _ => false,
        }
    }

    /// Checks recursively that no JSON object contains duplicate keys.
    pub fn check_no_duplicate_keys(&self) -> Result<(), String> {
        match self {
            Value::Array(items) => {
                for item in items {
                    item.check_no_duplicate_keys()?;
                }
                Ok(())
            }
            Value::Object(entries) => {
                let mut seen: Vec<&str> = Vec::with_capacity(entries.len());
                for (k, v) in entries {
                    if seen.contains(&k.as_str()) {
                        return Err(format!("duplicate JSON object key: {k:?}"));
                    }
                    seen.push(k.as_str());
                    v.check_no_duplicate_keys()?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

/// Parses strict UTF-8 bytes as RFC 8259 JSON with `MAX_JSON_DEPTH`.
pub fn parse_bytes(bytes: &[u8]) -> Result<Value, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 in JSON: {e}"))?;
    parse(text)
}

/// Parses an RFC 8259 JSON string with `MAX_JSON_DEPTH`.
pub fn parse(input: &str) -> Result<Value, String> {
    parse_with_max_depth(input, MAX_JSON_DEPTH)
}

/// Parses an RFC 8259 JSON string with a caller-specified maximum nesting depth.
pub fn parse_with_max_depth(input: &str, max_depth: usize) -> Result<Value, String> {
    let mut p = Parser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
        max_depth,
    };
    p.skip_ws();
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!(
            "unexpected trailing byte 0x{:02x} at offset {}",
            p.bytes[p.pos], p.pos
        ));
    }
    Ok(val)
}

/// Serializes a JSON value in deterministic compact form with sorted object keys.
pub fn to_string_compact(val: &Value) -> String {
    let mut out = String::new();
    write_value(val, &mut out, None, 0);
    out
}

/// Serializes a JSON value in deterministic pretty form (2-space indent, sorted object keys).
/// Does not append a trailing newline; callers requiring POSIX trailing `\n` append it.
pub fn to_string_pretty_sorted(val: &Value) -> String {
    let mut out = String::new();
    write_value(val, &mut out, Some(2), 0);
    out
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
    max_depth: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            match b {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        let end = self
            .pos
            .checked_add(lit.len())
            .ok_or_else(|| "JSON offset overflow".to_string())?;
        if end > self.bytes.len() || &self.bytes[self.pos..end] != lit {
            return Err(format!(
                "expected {:?} at offset {}",
                String::from_utf8_lossy(lit),
                self.pos
            ));
        }
        self.pos = end;
        Ok(())
    }

    fn parse_value(&mut self) -> Result<Value, String> {
        let b = self
            .peek()
            .ok_or_else(|| format!("unexpected EOF at offset {}", self.pos))?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(Value::String),
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(Value::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(Value::Bool(false))
            }
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(Value::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_number().map(Value::Number),
            other => Err(format!(
                "unexpected byte 0x{other:02x} at offset {}",
                self.pos
            )),
        }
    }

    fn enter_container(&mut self) -> Result<(), String> {
        if self.depth >= self.max_depth {
            return Err(format!(
                "JSON recursion depth cap ({}) exceeded at offset {}",
                self.max_depth, self.pos
            ));
        }
        self.depth += 1;
        Ok(())
    }

    fn parse_array(&mut self) -> Result<Value, String> {
        self.enter_container()?;
        self.pos += 1; // skip '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Array(items));
        }
        loop {
            self.skip_ws();
            let v = self.parse_value()?;
            items.push(v);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => {
                    self.depth -= 1;
                    return Ok(Value::Array(items));
                }
                Some(other) => {
                    return Err(format!(
                        "expected ',' or ']' in array at offset {}, got 0x{other:02x}",
                        self.pos.saturating_sub(1)
                    ));
                }
                None => return Err("unterminated JSON array".to_string()),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Value, String> {
        self.enter_container()?;
        self.pos += 1; // skip '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!(
                    "expected string key in object at offset {}",
                    self.pos
                ));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            match self.bump() {
                Some(b':') => {}
                _ => {
                    return Err(format!(
                        "expected ':' after object key at offset {}",
                        self.pos.saturating_sub(1)
                    ));
                }
            }
            self.skip_ws();
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => {
                    self.depth -= 1;
                    return Ok(Value::Object(entries));
                }
                Some(other) => {
                    return Err(format!(
                        "expected ',' or '}}' in object at offset {}, got 0x{other:02x}",
                        self.pos.saturating_sub(1)
                    ));
                }
                None => return Err("unterminated JSON object".to_string()),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| "JSON offset overflow".to_string())?;
        if end > self.bytes.len() {
            return Err(format!("truncated \\u escape at offset {}", self.pos));
        }
        let mut val = 0u16;
        for &b in &self.bytes[self.pos..end] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => {
                    return Err(format!(
                        "invalid hex digit 0x{b:02x} in \\u escape at offset {}",
                        self.pos
                    ));
                }
            };
            val = (val << 4) | d;
        }
        self.pos = end;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.bump() != Some(b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        let mut out = String::new();
        let mut seg_start = self.pos;

        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let s = std::str::from_utf8(&self.bytes[seg_start..self.pos])
                    .map_err(|e| format!("invalid UTF-8 inside JSON string: {e}"))?;
                out.push_str(s);
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                let s = std::str::from_utf8(&self.bytes[seg_start..self.pos])
                    .map_err(|e| format!("invalid UTF-8 inside JSON string: {e}"))?;
                out.push_str(s);
                self.pos += 1;
                let esc = self
                    .bump()
                    .ok_or_else(|| "unterminated escape sequence in JSON string".to_string())?;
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
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            // High surrogate: must be immediately followed by \uXXXX low surrogate.
                            if self.bytes.get(self.pos) != Some(&b'\\')
                                || self.bytes.get(self.pos + 1) != Some(&b'u')
                            {
                                return Err(format!(
                                    "lone high surrogate \\u{u1:04x} at offset {}",
                                    self.pos
                                ));
                            }
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err(format!(
                                    "invalid low surrogate \\u{u2:04x} after \\u{u1:04x}"
                                ));
                            }
                            let cp = 0x1_0000u32
                                + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| format!("invalid Unicode scalar U+{cp:04X}"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return Err(format!(
                                "lone low surrogate \\u{u1:04x} at offset {}",
                                self.pos
                            ));
                        } else {
                            let ch = char::from_u32(u1 as u32)
                                .ok_or_else(|| format!("invalid Unicode scalar U+{u1:04X}"))?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!(
                            "invalid escape sequence '\\{}' (0x{other:02x}) at offset {}",
                            other as char,
                            self.pos.saturating_sub(1)
                        ));
                    }
                }
                seg_start = self.pos;
            } else if b < 0x20 {
                return Err(format!(
                    "unescaped control character 0x{b:02x} in JSON string at offset {}",
                    self.pos
                ));
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("leading zero in JSON number at offset {start}"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at offset {start}")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(format!(
                    "expected fractional digit in JSON number at offset {frac_start}"
                ));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(format!(
                    "expected exponent digit in JSON number at offset {exp_start}"
                ));
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| format!("invalid UTF-8 in number: {e}"))?;
        let n = slice
            .parse::<f64>()
            .map_err(|e| format!("invalid JSON number {slice:?}: {e}"))?;
        if !n.is_finite() {
            return Err(format!("non-finite JSON number {slice:?} at offset {start}"));
        }
        Ok(n)
    }
}

fn write_value(val: &Value, out: &mut String, indent: Option<usize>, level: usize) {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => write_number(*n, out),
        Value::String(s) => write_escaped_string(s, out),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            if let Some(step) = indent {
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('\n');
                    push_spaces(out, (level + 1) * step);
                    write_value(item, out, indent, level + 1);
                }
                out.push('\n');
                push_spaces(out, level * step);
            } else {
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_value(item, out, None, level + 1);
                }
            }
            out.push(']');
        }
        Value::Object(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut sorted: Vec<&(String, Value)> = entries.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));

            out.push('{');
            if let Some(step) = indent {
                for (i, (k, v)) in sorted.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('\n');
                    push_spaces(out, (level + 1) * step);
                    write_escaped_string(k, out);
                    out.push_str(": ");
                    write_value(v, out, indent, level + 1);
                }
                out.push('\n');
                push_spaces(out, level * step);
            } else {
                for (i, (k, v)) in sorted.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_string(k, out);
                    out.push(':');
                    write_value(v, out, None, level + 1);
                }
            }
            out.push('}');
        }
    }
}

#[inline]
fn push_spaces(out: &mut String, count: usize) {
    for _ in 0..count {
        out.push(' ');
    }
}

fn write_number(n: f64, out: &mut String) {
    if !n.is_finite() {
        out.push_str("null");
        return;
    }
    if n == 0.0 {
        out.push('0');
        return;
    }
    // Emit exact integers within IEEE-754 exact-integer range without trailing `.0`.
    if n.fract() == 0.0 && n.abs() <= 9_007_199_254_740_992.0 {
        use std::fmt::Write;
        let _ = write!(out, "{}", n as i64);
    } else {
        use std::fmt::Write;
        let _ = write!(out, "{n}");
    }
}

fn write_escaped_string(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let b = c as u8;
                out.push_str("\\u00");
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_values_and_sorted_serialization() {
        let raw = r#"  { "z": [1, true, false, null, -0.0, 2.5], "a": "hi" }  "#;
        let v = parse(raw).expect("valid JSON");
        assert_eq!(
            to_string_compact(&v),
            r#"{"a":"hi","z":[1,true,false,null,0,2.5]}"#
        );
        assert_eq!(
            to_string_pretty_sorted(&v),
            "{\n  \"a\": \"hi\",\n  \"z\": [\n    1,\n    true,\n    false,\n    null,\n    0,\n    2.5\n  ]\n}"
        );
    }

    #[test]
    fn test_unicode_escapes_and_surrogate_pairs() {
        let v = parse(r#"["\u0041", "\uD83D\uDE00", "\u3042", "line\n\t\"\\\/\b\f\r\u0001"]"#)
            .expect("valid unicode escapes");
        let arr = v.as_array().expect("array");
        assert_eq!(arr[0].as_str(), Some("A"));
        assert_eq!(arr[1].as_str(), Some("😀"));
        assert_eq!(arr[2].as_str(), Some("あ"));
        assert_eq!(arr[3].as_str(), Some("line\n\t\"\\/\u{0008}\u{000C}\r\u{0001}"));

        // Round-trip escaped serialization.
        let encoded = to_string_compact(&v);
        let decoded = parse(&encoded).expect("roundtrip parse");
        assert_eq!(decoded, v);

        // Reject lone high/low surrogates and invalid escapes.
        assert!(parse(r#""\uD83D""#).is_err());
        assert!(parse(r#""\uD83D\u0041""#).is_err());
        assert!(parse(r#""\uDE00""#).is_err());
        assert!(parse(r#""\u123""#).is_err());
        assert!(parse(r#""\x41""#).is_err());
        assert!(parse("\"raw\nnewline\"").is_err());
        assert!(parse("\"raw\x00nul\"").is_err());
    }

    #[test]
    fn test_depth_cap_prevents_stack_overflow() {
        let ok_nested = "[".repeat(MAX_JSON_DEPTH) + &"]".repeat(MAX_JSON_DEPTH);
        assert!(parse(&ok_nested).is_ok());

        let too_deep_arr = "[".repeat(MAX_JSON_DEPTH + 1) + &"]".repeat(MAX_JSON_DEPTH + 1);
        assert!(parse(&too_deep_arr).is_err());

        let too_deep_obj = "{\"a\":".repeat(MAX_JSON_DEPTH + 1)
            + "1"
            + &"}".repeat(MAX_JSON_DEPTH + 1);
        assert!(parse(&too_deep_obj).is_err());

        let extreme = "[".repeat(10_000) + &"]".repeat(10_000);
        assert!(parse(&extreme).is_err());
    }

    #[test]
    fn test_strict_numbers_and_syntax_errors() {
        for bad in [
            "",
            "   ",
            "01",
            "-01",
            "+1",
            "1.",
            ".5",
            "1e",
            "1e+",
            "1e309",
            "NaN",
            "Infinity",
            "[1,]",
            "{\"a\":1,}",
            "{\"a\" 1}",
            "{\"a\":1} trailing",
            "\"unterminated",
            "[1, 2",
            "{\"a\": 1",
        ] {
            assert!(parse(bad).is_err(), "expected error for input {bad:?}");
        }
        assert!(parse_bytes(&[0xff, 0xfe]).is_err());
    }

    #[test]
    fn test_duplicate_key_detection() {
        let v = parse(r#"{"a": 1, "b": {"x": 2, "x": 3}}"#).expect("syntax valid");
        assert!(v.check_no_duplicate_keys().is_err());
        let ok = parse(r#"{"a": 1, "b": {"x": 2, "y": 3}}"#).expect("syntax valid");
        assert!(ok.check_no_duplicate_keys().is_ok());
    }
}
