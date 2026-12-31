use crate::lint::{lint_kernel_source, PreflightPolicy};

#[test]
fn test_kp06_catches_mixed_case_atol_rtol_relaxation() {
    let src = "def run(x):\n    ATol = 0.5\n    rTol = 0.25\n    return x\n";
    let rep = lint_kernel_source(src, &PreflightPolicy::default());
    assert!(
        !rep.passed,
        "expected mixed-case ATol/rTol >= 0.1 to fail KP06"
    );
    let kp06_count = rep
        .diagnostics
        .iter()
        .filter(|d| d.rule_id == "KP06")
        .count();
    assert_eq!(kp06_count, 2);
}
