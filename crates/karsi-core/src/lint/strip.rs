//! Zero-`Vec<char>` ASCII-delimiter byte-slice comment and string stripper.
//!
//! Because multi-byte UTF-8 codepoints only use bytes `0x80..=0xFF`, every ASCII
//! delimiter (`\n`, `\r`, `\\`, `#`, `/`, `*`, `"`, `'`) lies on an exact UTF-8
//! char boundary, allowing contiguous `&source[run_start..i]` slice copies.

/// Stateful lexer-based comment and string literal stripper preserving line numbers.
/// Replaces string literal bodies with `""` so `#` inside strings never truncates
/// trailing code (e.g. `x = "#"; import subprocess`), and removes `#`, `//`, and
/// `/* ... */` comments outside strings.
pub fn strip_comments_and_strings(source: &str) -> Vec<(usize, String)> {
    strip_comments_and_strings_for_lang(source, false)
}

/// Language-aware comment and string literal stripper preserving line numbers.
/// When `c_like` is true, `#` is preserved so C/C++/CUDA/MACA/HIP preprocessor
/// directives (`#include`, `#pragma`) remain visible to static lint rules.
pub fn strip_comments_and_strings_for_lang(source: &str, c_like: bool) -> Vec<(usize, String)> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut lineno = 1usize;
    let mut cur = String::new();
    let mut out: Vec<(usize, String)> = Vec::with_capacity(len / 32 + 1);
    let mut run_start: Option<usize> = None;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum State {
        Code,
        LineComment,
        BlockComment,
        Str { quote: u8, triple: bool, raw: bool },
    }
    let mut state = State::Code;

    let flush_run = |cur: &mut String, run_start: &mut Option<usize>, end: usize| {
        if let Some(s) = run_start.take() {
            if end > s {
                cur.push_str(&source[s..end]);
            }
        }
    };

    while i < len {
        let b = bytes[i];
        let next = if i + 1 < len { bytes[i + 1] } else { 0 };
        let next2 = if i + 2 < len { bytes[i + 2] } else { 0 };

        match state {
            State::Code => {
                if b == b'\n' {
                    flush_run(&mut cur, &mut run_start, i);
                    out.push((lineno, std::mem::take(&mut cur)));
                    lineno += 1;
                    i += 1;
                } else if c_like
                    && b == b'\\'
                    && (next == b'\n' || (next == b'\r' && next2 == b'\n'))
                {
                    flush_run(&mut cur, &mut run_start, i);
                    lineno += 1;
                    i += if next == b'\r' { 3 } else { 2 };
                } else if !c_like && b == b'#' {
                    flush_run(&mut cur, &mut run_start, i);
                    state = State::LineComment;
                    i += 1;
                } else if c_like && b == b'/' && next == b'/' {
                    flush_run(&mut cur, &mut run_start, i);
                    state = State::LineComment;
                    i += 2;
                } else if c_like && b == b'/' && next == b'*' {
                    flush_run(&mut cur, &mut run_start, i);
                    state = State::BlockComment;
                    i += 2;
                } else if b == b'"' || b == b'\'' {
                    if c_like && b == b'\'' {
                        let prev = if i > 0 { bytes[i - 1] } else { 0 };
                        if prev.is_ascii_alphanumeric() && next.is_ascii_alphanumeric() {
                            if run_start.is_none() {
                                run_start = Some(i);
                            }
                            i += 1;
                            continue;
                        }
                    }
                    flush_run(&mut cur, &mut run_start, i);
                    let is_raw = if !c_like {
                        is_python_raw_prefix(source, bytes, i)
                    } else {
                        false
                    };
                    let triple = next == b && next2 == b;
                    cur.push_str("\"\"");
                    state = State::Str {
                        quote: b,
                        triple,
                        raw: is_raw,
                    };
                    i += if triple { 3 } else { 1 };
                } else {
                    if run_start.is_none() {
                        run_start = Some(i);
                    }
                    i += 1;
                }
            }
            State::LineComment => {
                if b == b'\n' {
                    out.push((lineno, std::mem::take(&mut cur)));
                    lineno += 1;
                    state = State::Code;
                }
                i += 1;
            }
            State::BlockComment => {
                if b == b'\n' {
                    out.push((lineno, std::mem::take(&mut cur)));
                    lineno += 1;
                    i += 1;
                } else if b == b'*' && next == b'/' {
                    cur.push(' ');
                    state = State::Code;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            State::Str { quote, triple, raw } => {
                if !raw && b == b'\\' && i + 1 < len {
                    if next == b'\n' {
                        out.push((lineno, std::mem::take(&mut cur)));
                        lineno += 1;
                        i += 2;
                    } else {
                        // Advance by one full UTF-8 scalar after backslash so `\<multibyte>` never splits.
                        let step = source[i + 1..].chars().next().map_or(1, |c| c.len_utf8());
                        i += 1 + step;
                    }
                } else if triple && b == quote && next == quote && next2 == quote {
                    state = State::Code;
                    i += 3;
                } else if !triple && b == quote {
                    state = State::Code;
                    i += 1;
                } else if b == b'\n' {
                    out.push((lineno, std::mem::take(&mut cur)));
                    lineno += 1;
                    if !triple {
                        state = State::Code;
                    }
                    i += 1;
                } else {
                    i += 1;
                }
            }
        }
    }
    flush_run(&mut cur, &mut run_start, len);
    if !cur.is_empty() || source.is_empty() || !source.ends_with('\n') {
        out.push((lineno, cur));
    }
    out
}

fn prev_char_boundary(source: &str, idx: usize) -> Option<(usize, char)> {
    source[..idx].char_indices().next_back()
}

fn is_python_raw_prefix(source: &str, bytes: &[u8], quote_idx: usize) -> bool {
    if quote_idx == 0 {
        return false;
    }
    let p1 = bytes[quote_idx - 1];
    if !p1.is_ascii_alphabetic() {
        return false;
    }
    let before1 = prev_char_boundary(source, quote_idx - 1).map_or('\0', |(_, c)| c);
    let raw1 = (p1 == b'r' || p1 == b'R') && !before1.is_ascii_alphanumeric() && before1 != '_';
    if raw1 {
        return true;
    }
    if quote_idx < 2 || !bytes[quote_idx - 2].is_ascii_alphabetic() {
        return false;
    }
    let p2 = bytes[quote_idx - 2];
    let before2 = prev_char_boundary(source, quote_idx - 2).map_or('\0', |(_, c)| c);
    (((p1 == b'r' || p1 == b'R') && matches!(p2, b'b' | b'B' | b'f' | b'F'))
        || ((p2 == b'r' || p2 == b'R') && matches!(p1, b'b' | b'B' | b'f' | b'F')))
        && !before2.is_ascii_alphanumeric()
        && before2 != '_'
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_byte_stripper_utf8_raw_strings_and_cpp14_digits() {
        let py = "x = \"中文 # not comment 🚀\"; y = r'raw\\'\n# 注释\nz = fr\"\"\"multi\nline\"\"\" + 1\n";
        let lines = strip_comments_and_strings(py);
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0], (1, "x = \"\"; y = r\"\"".to_string()));
        assert_eq!(lines[1], (2, "".to_string()));
        assert_eq!(lines[3], (4, " + 1".to_string()));

        let cu = "int n = 1'024'000; /* 块注释 */\n#pragma unroll\nchar c = '('; // 行注释\n";
        let clines = strip_comments_and_strings_for_lang(cu, true);
        assert_eq!(clines.len(), 3);
        assert_eq!(clines[0], (1, "int n = 1'024'000;  ".to_string()));
        assert_eq!(clines[1], (2, "#pragma unroll".to_string()));
        assert_eq!(clines[2], (3, "char c = \"\"; ".to_string()));
    }
}
