//! Deterministic Rust verification, UQ pruning, Variant Zoo oracle, and
//! mechanical lint core for `kernel-agent-rsi`.

#[macro_use]
mod re_cache;
mod diag_fast;
mod diag_ptxas;
mod leak_fast;

pub mod diag;
pub mod ipc;
pub mod leak;
pub mod lint;
pub mod megakernel;
pub mod oracle;
pub mod predicate;
pub mod profiler;
pub mod uq;
pub mod verdict;

pub const IPC_SCHEMA: &str = "karsi-ipc/v1";
pub const COLD_SCHEMA: &str = "kernel-agent-rsi-cold/v1";
pub const ENVIRONMENT_SCHEMA: &str = "kernel-agent-rsi-env/v1";
pub const PROFILE_SCHEMA: &str = "karsi-profile/v1";
