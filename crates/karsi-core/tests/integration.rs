use std::io::Write;
use std::process::{Command, Stdio};

use serde_json::{json, Value};

#[test]
fn test_ipc_jsonl_roundtrip() {
    let bin = env!("CARGO_BIN_EXE_karsi-verify");
    let mut child = Command::new(bin)
        .arg("ipc")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn karsi-verify ipc");

    let reqs = vec![
        json!({"schema": "karsi-ipc/v1", "id": 1, "op": "selftest", "payload": {}}),
        json!({"schema": "karsi-ipc/v1", "id": 2, "op": "byte_floor", "payload": {
            "measured_us": 1.5,
            "required_bytes": 4194304,
            "copy_bandwidth_gbps": 1000.0,
            "launch_floor_us": 2.0
        }}),
        json!({"schema": "karsi-ipc/v1", "id": 3, "op": "lint_memory", "payload": {
            "content": "---\nverified: 2026-12-21\nsources: [ep-bad]\n---\nSafe body.\n",
            "config": {"known_episode_ids": ["ep-good"]}
        }}),
        json!({"schema": "karsi-ipc/v1", "id": 4, "op": "unknown_op", "payload": {}}),
    ];

    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for r in &reqs {
            writeln!(stdin, "{r}").unwrap();
        }
    }

    let output = child.wait_with_output().expect("wait karsi-verify");
    assert!(output.status.success(), "ipc exited {:?}", output.status);

    let text = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<Value> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 4);

    assert_eq!(lines[0]["ok"], true);
    assert_eq!(lines[0]["result"]["passed"], true);

    assert_eq!(lines[1]["ok"], true);
    assert_eq!(lines[1]["result"]["suspicious"], true);

    assert_eq!(lines[2]["ok"], true);
    assert_eq!(lines[2]["result"]["passed"], false);
    assert_eq!(lines[2]["result"]["diagnostics"][0]["rule_id"], "ML01");

    assert_eq!(lines[3]["ok"], false);
    assert!(lines[3]["error"]
        .as_str()
        .unwrap()
        .contains("unknown IPC op"));
}
