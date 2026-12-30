# Labels for the bugfix-pair corpora

`labels.jsonl` has one row per pair, keyed by the corpus `id`. Model annotators assigned the labels from the diff and the pre-fix file; they never saw verifier output.

| Field | Meaning |
| --- | --- |
| `kind` | `defect_fix`, `hardening`, `feature`, `refactor`, `build_compat`, `perf`, `docs` |
| `vis` | For defect fixes: `single_file` (decidable from the pre-fix file alone), `cross_file`, `needs_spec` |
| `cls` | Failure mechanism, e.g. `int_overflow`, `warp_width`, `logic` |
| `lines` | Defect lines in the pre-fix file |
| `why`, `conf` | Trigger and consequence; annotator confidence |

Coverage: 535 of 775 pairs. 240 pairs are unlabelled because three of the eight annotation shards stopped early; pairs were shuffled before sharding. Of the labelled pairs 293 are defect fixes, 153 of them `single_file`. Rows for the first-round 184-pair corpus are included although that corpus is not in `testdata/`; totals that include it (47 of 153) cannot be reproduced from the repository alone.

Limits: single annotation per pair, no second model annotator. A separate reading of 27 pairs agreed on fix versus non-fix for 24.
