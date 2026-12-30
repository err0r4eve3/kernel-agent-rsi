use karsi_core::leak::scan_path;
use std::fs;

#[test]
fn leak_scan_skips_pycache_dirs() {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!("karsi-leak-pycache-{pid}-{nanos}"));
    fs::create_dir_all(tmp.join("examples/_shared/__pycache__")).unwrap();
    fs::write(tmp.join("examples/_shared/ok.py"), "x = 1\n").unwrap();
    // Plant a string inside __pycache__ to prove __pycache__ is never walked during parallel Python runs.
    let planted = format!("/{}/ephemeral/mod.pyc", "Users");
    fs::write(
        tmp.join("examples/_shared/__pycache__/mod.cpython-313.pyc.9999"),
        planted,
    )
    .unwrap();

    let rep = scan_path(&tmp, &[]).unwrap();
    let _ = fs::remove_dir_all(&tmp);
    assert!(
        rep.passed && rep.hit_count == 0 && rep.scanned_files == 1,
        "{rep:?}"
    );
}
