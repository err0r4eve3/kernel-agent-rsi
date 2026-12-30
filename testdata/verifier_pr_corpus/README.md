# Multi-Vendor GPU Kernel Bugfix PR Corpus (`karsi-verifier-pr-corpus/v1`)

Curated real-world GPU operator bugfix pairs (`before_source` -> `after_source`) covering **NVIDIA (`cuda`)**, **AMD (`rocm`)**, and **MetaX (`maca`)** operator libraries, used to benchmark and regression-test `karsi-core` static & symbolic kernel verification (`KP01`–`KP48`).

## Files & Vendor Shards

| File | Vendor | Backend | Pairs | Snapshots | Languages Covered |
| --- | --- | --- | ---: | ---: | --- |
| `nvidia_pairs.jsonl` | `nvidia` | `cuda` | 163 | 326 | `triton`, `cuda_cpp`, `tilelang` |
| `amd_pairs.jsonl` | `amd` | `rocm` | 99 | 198 | `triton`, `hip_cpp`, `tilelang` |
| `metax_pairs.jsonl` | `metax` | `maca` | 83 | 166 | `triton`, `maca_cpp`, `tilelang` |
| `manifest.json` | all | all | **345** | **690** | SHA-256 checksums, repo/license/layer/split index |
| `NOTICE.md` | — | — | — | — | Verified permissive SPDX licenses & sanitization rules |

## Record Schema & Full Provenance

Every JSONL line is one self-contained bugfix pair retaining full upstream provenance:

- `id`: Deterministic stable slug (`<vendor>__<repo>__pr<num>|c_<sha8>__<stem>`).
- `split`: Deterministic 50/50 rule-development vs holdout evaluation split (`int(sha256(id)[:8], 16) % 2 == 0 -> "dev"`, else `"holdout"`).
- `vendor` / `backend` / `language`: Hardware vendor (`nvidia` | `amd` | `metax`), runtime backend (`cuda` | `rocm` | `maca`), and kernel DSL (`triton` | `cuda_cpp` | `hip_cpp` | `maca_cpp` | `tilelang`).
- `repo` / `license` / `pr_number` / `source_url`: Upstream GitHub `owner/repo`, verified SPDX license (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`), PR number (if PR-merged), and canonical GitHub PR/commit URL.
- `buggy_commit` / `fixed_commit` / `merged_at` / `file_path` / `title`: Exact 40-char parent and fix Git SHAs, merge timestamp, repository-relative kernel file path, and commit/PR title.
- `defect_layer` / `defect_tags`: Defect taxonomy (`L1_spatial_sync_abi` = spatial OOB, stride/contiguity, 32-bit pointer overflow, divergent barrier, Wave64 mask/MMA layout, graph-capture host sync; `L2_numerical_precision` = online softmax `-inf`/softcap NaN, low-precision accumulation drift, formula edge cases).
- `before_sha256` / `after_sha256` / `diff_unified` / `before_source` / `after_source`: Content-addressed SHA-256 digests, unified patch hunk, and complete pre-fix / post-fix kernel sources.

## Scoring

A pair is *detected* when a rule fires inside a changed hunk before the fix and fires fewer times in the same hunk after it. The reversed control swaps before and after; always report both. Labels (is it a real fix, is it decidable from the single file) live in `testdata/verifier_labels/labels.jsonl`, keyed by `id`.

## Running Integrity & Differential Regression Tests

```sh
cargo test --release -p karsi-core --test pr_corpus -- --nocapture
./target/release/karsi-verify leak-check testdata/verifier_pr_corpus
```
