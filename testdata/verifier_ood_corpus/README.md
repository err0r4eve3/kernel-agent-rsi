# Unseen-Repository OOD GPU Kernel Bugfix PR Corpus

- Records: `246` before/after GPU kernel bugfix pairs (`492` snapshots)
- Repositories: `17` permissive-licensed upstream repositories with **0 overlap** against `testdata/verifier_pr_corpus/`
- Pre-registered verifier binary SHA-256: `bb2294f70914a7f6b75f062e7aea591d49abd6aa4c2f57000f86bf3028fbf43c`
- Temporal median split cutoff: `2024-06-27T09:38:13Z`

> **Correction (2026-12-30).** This set was scored blind once and has since been read pair by pair: treat it as *development* data. It was harvested by title keywords, so it also holds refactors, features and build fixes; see `testdata/verifier_labels/`. Under strict scoring (`crates/karsi-core/tests/common/mod.rs`) the pre-registered verifier detects 1/246, against 3/246 for the reversed control, i.e. no measurable signal.
