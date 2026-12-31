use super::{excerpt_of, LintDiagnostic, Severity};

pub(super) fn unquote_outer(raw: &str) -> &str {
    let val = raw.trim();
    if val.len() >= 2
        && ((val.starts_with('"') && val.ends_with('"'))
            || (val.starts_with('\'') && val.ends_with('\'')))
    {
        &val[1..val.len() - 1]
    } else {
        val
    }
}

pub(super) fn wc_or_root_str(
    wc: Option<&serde_json::Map<String, serde_json::Value>>,
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> String {
    if let Some(s) = wc.and_then(|w| w.get(key)).and_then(|v| v.as_str()) {
        let t = s.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    obj.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

pub(super) fn check_guard_lint(
    rule_id: &str,
    when_guard: &str,
    boundary_guard: &str,
    diags: &mut Vec<LintDiagnostic>,
) {
    if when_guard.is_empty() && boundary_guard.is_empty() {
        return;
    }
    match crate::predicate::validate_effective_guard(when_guard, boundary_guard) {
        Ok(v) if !v.satisfiable => {
            diags.push(LintDiagnostic {
                rule_id: rule_id.into(),
                severity: Severity::Error,
                line: 1,
                message: "vacuous-guard: when_guard && !boundary_guard is unsatisfiable".into(),
                excerpt: excerpt_of(&format!("when=({when_guard}) boundary=({boundary_guard})")),
            });
        }
        Ok(_) => {}
        Err(e) => {
            diags.push(LintDiagnostic {
                rule_id: rule_id.into(),
                severity: Severity::Error,
                line: 1,
                message: format!("invalid-guard-syntax: {e}"),
                excerpt: excerpt_of(&format!("{when_guard} {boundary_guard}")),
            });
        }
    }
}
