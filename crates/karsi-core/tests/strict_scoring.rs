mod common;

use common::{parse_hunks, score_pair, Hunk};
use serde_json::{json, Value};

fn pair(before: &str, after: &str, diff: &str) -> Value {
    json!({"id": "t", "backend": "cuda", "language": "triton",
           "before_source": before, "after_source": after, "diff_unified": diff})
}

/// `tl.program_id * stride` without int64 promotion: fires on the offset line.
fn kernel(offset: &str, tail: &str) -> String {
    format!(
        "import triton\nimport triton.language as tl\n\n@triton.jit\ndef k(x, stride, n, B: tl.constexpr):\n    row = {offset}\n    cols = tl.arange(0, B)\n    v = tl.load(x + row + cols, mask=cols < n, other=0.0)\n    tl.store(x + row + cols, v, mask=cols < n)\n{tail}"
    )
}
const BUGGY: &str = "tl.program_id(0) * stride";
const FIXED: &str = "tl.program_id(0).to(tl.int64) * stride";

#[test]
fn hunk_ranges_cover_both_sides_and_default_length() {
    assert_eq!(
        parse_hunks("@@ -6,2 +6,3 @@ def k\n-a\n+b\n@@ -20 +21 @@\n"),
        vec![
            Hunk {
                old: (6, 7),
                new: (6, 8)
            },
            Hunk {
                old: (20, 20),
                new: (21, 21)
            }
        ]
    );
}

#[test]
fn real_fix_counts_and_its_reverse_is_the_control() {
    let (b, a) = (kernel(BUGGY, ""), kernel(FIXED, ""));
    let fwd = score_pair(&pair(&b, &a, "@@ -6,4 +6,4 @@\n"));
    assert!(!fwd.detected.is_empty(), "{fwd:?}");
    assert!(fwd.reversed.is_empty(), "{fwd:?}");
    let rev = score_pair(&pair(&a, &b, "@@ -6,4 +6,4 @@\n"));
    assert!(
        rev.detected.is_empty() && !rev.reversed.is_empty(),
        "{rev:?}"
    );
}

/// Regression for the inflated 2026-12-30 numbers: rewording a line that still warns, or clearing
/// a warning outside the changed hunk, must not count as a detection.
#[test]
fn text_drift_and_out_of_hunk_changes_do_not_count() {
    let b = kernel(BUGGY, "");
    let reworded = kernel("tl.program_id(0)  *  stride  # same bug", "");
    let s = score_pair(&pair(&b, &reworded, "@@ -6,1 +6,1 @@\n"));
    assert!(s.detected.is_empty() && s.reversed.is_empty(), "{s:?}");

    let s = score_pair(&pair(&b, &kernel(FIXED, ""), "@@ -1,2 +1,2 @@\n"));
    assert!(s.detected.is_empty(), "{s:?}");
}

/// `KARSI_PAIRS=<jsonl> cargo test --test strict_scoring -- --ignored --nocapture`
#[test]
#[ignore = "needs KARSI_PAIRS pointing at a pair corpus outside testdata"]
fn score_external_pairs() {
    let path = std::env::var("KARSI_PAIRS").expect("KARSI_PAIRS");
    let scores: Vec<_> = std::fs::read_to_string(&path)
        .expect("read KARSI_PAIRS")
        .lines()
        .map(|l| score_pair(&serde_json::from_str(l).expect("pair json")))
        .collect();
    assert!(!scores.is_empty());
    common::print_ladder(
        "external",
        &common::tally_ladder(&scores, &common::load_labels()),
    );
    common::dump_scores("external", &scores);
}
