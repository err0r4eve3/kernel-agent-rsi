//! Whole-file SIMD-prefiltered secret check and cached redaction regex for `leak`.
//!
//! Reuses `crate::lint::secret_rules()` directly over whole-file `text` (8 literal-prefixed
//! SIMD scans per file instead of `lines * 8` calls) without paying `RegexSet` compilation cost.

use regex::Regex;
use std::sync::OnceLock;

pub(crate) fn sshpass_redact_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(&format!(r"(?i)\bssh{}\s+-p\s+\S+", "pass")).expect("valid sshpass regex")
    })
}

pub(crate) fn file_may_have_leak(
    text: &str,
    rules: &[(&'static str, Regex)],
    extra: &[(String, Regex)],
) -> bool {
    rules.iter().any(|(_, re)| re.is_match(text)) || extra.iter().any(|(_, re)| re.is_match(text))
}
