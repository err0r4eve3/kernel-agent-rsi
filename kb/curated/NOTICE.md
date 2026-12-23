# Curated GPU Knowledge Cards — Attribution & Wash Log

All cards in `kb/curated/` use the `karsi-kb-card/v1` (`clean-1.3`-compatible) JSON schema and were curated using verified permissive-license upstream references (checked via GitHub API on 2026-12-23):

| Upstream Repository | Default Branch | GitHub SPDX | Status in `kb/curated/` |
| --- | --- | --- | --- |
| `macrogrants/alibaba-atrex-kernel-agent` (mirror; original `alibaba/atrex-kernel-agent` 404) | `main` | `Apache-2.0` | Schema (`clean-1.3` / `hw-1.0`) & dual-store isolation design referenced |
| `AMD-AGI/GEAK` | `main` | `Apache-2.0` | Triton ROCm config dict rules referenced (CDNA `v_mfma`/`xcd_swizzle`/`fp8_fnuz` washed out) |
| `amd/skills` | `main` | `MIT` | Operator taxonomy referenced |
| `OpenBMB/ForgeKernel` | `main` | `Apache-2.0` | Pure-hardware-vs-operator lint separation referenced |
| `ChaseZhang-ai/RSI-Kernel-Tune` | `main` | `Apache-2.0` | License whitelist separation referenced |
| `TongmingLAIC/AKO4X` | `main` | `MIT` | Dual-layer `WHEN (narrow/broad)` & dead-end card pattern referenced |
| `AMD-AGI/Hyperloom` | `main` | `MIT` | RDNA3 `gfx1100` support cross-checked |
| `ucb-bar/ModelBlaster` | `main` | `None` | **Excluded** (missing SPDX license) |

## Cross-Architecture Wash Rules Applied

1. **For `gfx1100` (RDNA3, Wave32)**: excluded all CDNA `v_mfma_*`, `AccVGPR`, `fp8_e4m3_fnuz`, `mfma_scale`, `xcd_swizzle`, Wave64 shuffle assumptions, and NVIDIA `wgmma`/`tcgen05`/TMA/PTX instructions.
2. **For `generic` Triton cards**: stripped hardcoded `num_warps`/`num_stages` and vendor-specific inline assembly.
3. **For `maca`/`c600` (Wave64)**: flagged `0xffffffffu` 32-lane masks, inline PTX, and >64 KiB shared-memory assumptions.
