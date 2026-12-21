//! Deterministic Rust verification, UQ pruning, Variant Zoo oracle, and
//! mechanical lint core for `kernel-agent-rsi`.

pub mod ipc;
pub mod leak;
pub mod lint;
pub mod oracle;
pub mod uq;
pub mod verdict;

pub const IPC_SCHEMA: &str = "karsi-ipc/v1";
pub const COLD_SCHEMA: &str = "kernel-agent-rsi-cold/v1";
pub const ENVIRONMENT_SCHEMA: &str = "kernel-agent-rsi-env/v1";
