package funnel

import (
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// FormatOccupancyCliff renders a compact one-line occupancy/cliff diagnostic comparing
// compiled register, shared/WSM, and spill metrics against the target ArchSpec limits.
// Returns "" when neither resource metrics nor cliff conditions are present.
func FormatOccupancyCliff(arch *verify.ArchSpec, nRegs *int, sharedBytes *int64, nSpills *int) string {
	if nRegs == nil && sharedBytes == nil && nSpills == nil {
		return ""
	}
	var parts []string
	if nSpills != nil && *nSpills > 0 {
		parts = append(parts, fmt.Sprintf("SPILL=%dB (cliff: local memory traffic; unroll double-buffers)", *nSpills))
	}
	if sharedBytes != nil && *sharedBytes > 0 {
		smemKiB := float64(*sharedBytes) / 1024.0
		isMACA := arch != nil && verify.InferBackendFromArch(arch.Name) == "maca"
		switch {
		case arch != nil && arch.MaxSharedMemPerWorkgroupBytes != nil && *arch.MaxSharedMemPerWorkgroupBytes > 0 && *sharedBytes > int64(*arch.MaxSharedMemPerWorkgroupBytes):
			maxKiB := float64(*arch.MaxSharedMemPerWorkgroupBytes) / 1024.0
			parts = append(parts, fmt.Sprintf("LDS=%.1fKiB>%.0fKiB/CTA (exceeds per-CTA ceiling)", smemKiB, maxKiB))
		case isMACA && smemKiB > 64.0:
			parts = append(parts, fmt.Sprintf("WSM=%.1fKiB>64KiB (exceeds C600/Wave64 single-CTA cap)", smemKiB))
		case isMACA && smemKiB > 32.0:
			parts = append(parts, fmt.Sprintf("WSM=%.1fKiB>32KiB (cliff: 2-CTA->1-CTA on 64KiB pool)", smemKiB))
		case arch != nil && arch.MaxSharedMemPerCUBytes != nil && *arch.MaxSharedMemPerCUBytes > 0:
			cuKiB := float64(*arch.MaxSharedMemPerCUBytes) / 1024.0
			maxCTAs := *arch.MaxSharedMemPerCUBytes / uint64(*sharedBytes)
			if maxCTAs <= 1 {
				parts = append(parts, fmt.Sprintf("LDS=%.1fKiB/%.0fKiB (cliff: 1 CTA/CU)", smemKiB, cuKiB))
			} else {
				parts = append(parts, fmt.Sprintf("LDS=%.1fKiB (%d CTA/CU by smem)", smemKiB, maxCTAs))
			}
		default:
			parts = append(parts, fmt.Sprintf("LDS=%.1fKiB", smemKiB))
		}
	}
	if nRegs != nil && *nRegs > 0 {
		warpSize := uint64(32)
		if arch != nil && arch.WarpSize != nil && *arch.WarpSize > 0 {
			warpSize = *arch.WarpSize
		}
		if arch != nil && arch.MaxRegsPerCU != nil && *arch.MaxRegsPerCU > 0 {
			maxWaves := *arch.MaxRegsPerCU / (uint64(*nRegs) * warpSize)
			limitWaves := uint64(0)
			if arch.MaxThreadsPerCU != nil && *arch.MaxThreadsPerCU > 0 {
				limitWaves = *arch.MaxThreadsPerCU / warpSize
			}
			if limitWaves > 0 && maxWaves > limitWaves {
				maxWaves = limitWaves
			}
			tag := ""
			if limitWaves > 0 && maxWaves*4 <= limitWaves {
				tag = " (low occupancy cliff)"
			} else if limitWaves > 0 && maxWaves*2 <= limitWaves {
				tag = " (<=50% occupancy)"
			}
			parts = append(parts, fmt.Sprintf("REG=%d (%d waves/CU%s)", *nRegs, maxWaves, tag))
		} else {
			parts = append(parts, fmt.Sprintf("REG=%d", *nRegs))
		}
	}
	if len(parts) == 0 {
		return ""
	}
	return strings.Join(parts, "; ")
}
