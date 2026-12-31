//! Fast lowered-IR skeleton diffing and spill/stack line pre-filtering for `diag`.

use regex::Regex;
use std::sync::OnceLock;

macro_rules! static_re {
    ($pat:literal $(,)?) => {{
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new($pat).expect("valid static regex"))
    }};
}

fn collect_exact_skeleton(ir_text: &str) -> Vec<String> {
    let re_ws = static_re!(r"\s+");
    let mut out = Vec::new();
    for raw in ir_text.lines() {
        let Some(clean) = crate::diag::is_ir_code_line(raw) else {
            continue;
        };
        out.push(re_ws.replace_all(clean, " ").trim().to_ascii_lowercase());
    }
    out
}

pub(crate) fn ir_skeletons_noop(control_ir: &str, candidate_ir: &str, is_recolor: bool) -> bool {
    let ctrl_exact = collect_exact_skeleton(control_ir);
    let cand_exact = collect_exact_skeleton(candidate_ir);
    if ctrl_exact == cand_exact {
        return true;
    }
    if is_recolor || ctrl_exact.len() != cand_exact.len() {
        return false;
    }
    let re_reg_num = static_re!(r"(%[a-zA-Z]+|\b(?:vns|ur|sr|[vVaAsSrRtTxX]))\d+");
    ctrl_exact.iter().zip(cand_exact.iter()).all(|(c, d)| {
        c == d || re_reg_num.replace_all(c, "$1<R>") == re_reg_num.replace_all(d, "$1<R>")
    })
}

pub(crate) fn scan_ir_line_spill_and_stack(low: &str) -> (usize, u64, bool) {
    let mut ops = 0usize;
    let mut bytes = 0u64;
    let mut saw = false;
    if low.contains("spill") {
        let re_spill_bytes = static_re!(r"(\d+)\s+bytes?\s+spill\s+(?:stores?|loads?)");
        for caps in re_spill_bytes.captures_iter(low) {
            saw = true;
            if let Ok(nb) = caps[1].parse::<u64>() {
                if nb > 0 {
                    ops += 1;
                    bytes = bytes.saturating_add(nb);
                }
            }
        }
    }
    if low.contains("stack") {
        let re_maca_stack = static_re!(r"(\d+)\s+bytes?\s+stack\s+frame");
        if let Some(caps) = re_maca_stack.captures(low) {
            saw = true;
            if let Ok(nb) = caps[1].parse::<u64>() {
                if nb > 0 {
                    ops += 1;
                    bytes = bytes.saturating_add(nb);
                }
            }
        }
    }
    (ops, bytes, saw)
}
