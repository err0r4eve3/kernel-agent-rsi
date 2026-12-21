# Design Decisions

- **2026-12-21 — Pure Python stdlib core**: Core package (`kernel_opt/`) requires zero third-party dependencies so the demo, mutant audit, verdict engine, and CI run without a GPU. Optional NumPy/PyTorch adapters stay outside core requirements.
- **2026-12-21 — Process-isolated ABBA/BAAB pairing**: Each timed measurement runs in its own subprocess with one source, one cache directory, and one case. Rejected in-process alternating loops due to device-code placement and allocator crosstalk.
- **2026-12-21 — Strict 7-state verdict precedence**: Measurement validity (`cold_protocols`, `environment_protocols`, cache/native identity, A/A drift) is checked before correctness and latency comparisons, so invalid runs always yield `CHECK_MEASUREMENT` with raw samples preserved.
- **2026-12-21 — Pluggable GPU monitors**: Abstracts `nvidia-smi`, `rocm-smi`, `mx-smi`, `noop`, and `mock` behind one minimal protocol instead of binding to a single vendor CLI.
- **2026-12-21 — Bilingual README + sanitized metrics**: `README.md` (English primary) paired with `README.zh-CN.md` and published competition aggregate metrics (2,314 experiments, 23 hardening commits, 643 -> 231 us), excluding all contest problemset sources, hostnames, credentials, and employer/internship details.
