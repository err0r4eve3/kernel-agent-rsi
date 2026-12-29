package funnel

import (
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// ExtractCompilerResourceStats derives peak per-thread registers, total spill bytes,
// and peak shared/LDS bytes from a parsed ptxas/hipcc/mxcc CompilerDiagReport when an
// external CLI adapter only emitted raw compiler stderr.
func ExtractCompilerResourceStats(cd verify.CompilerDiagReport) (regs *int, spills *int, smem *int64) {
	if cd.MaxRegistersPerThread != nil && *cd.MaxRegistersPerThread > 0 {
		v := int(*cd.MaxRegistersPerThread)
		regs = &v
	}
	maxSpill, maxSmem := maxDiagSpillAndSmem(cd)
	if cd.HasSpills || len(cd.Ptxas.Kernels) > 0 || len(cd.GenericResources) > 0 {
		sv := int(maxSpill)
		spills = &sv
	}
	if maxSmem > 0 {
		mv := int64(maxSmem)
		smem = &mv
	}
	return regs, spills, smem
}

func maxDiagSpillAndSmem(cd verify.CompilerDiagReport) (maxSpill, maxSmem uint64) {
	maxSpill = cd.Ptxas.TotalSpillBytes
	for _, k := range cd.Ptxas.Kernels {
		maxSmem = max(maxSmem, k.SmemBytes)
	}
	for _, g := range cd.GenericResources {
		maxSpill = max(maxSpill, g.SpillBytes)
		maxSmem = max(maxSmem, g.SmemBytes)
	}
	return maxSpill, maxSmem
}

func raiseMaxIntPtr(dst **int, cand *int) {
	if cand != nil && (*dst == nil || *cand > **dst) {
		v := *cand
		*dst = &v
	}
}

func raiseMaxInt64Ptr(dst **int64, cand *int64) {
	if cand != nil && (*dst == nil || *cand > **dst) {
		v := *cand
		*dst = &v
	}
}

func fillMissingScreenCompilerStats(rep *ScreenReport, arch *verify.ArchSpec, cd verify.CompilerDiagReport) {
	regs, spills, smem := ExtractCompilerResourceStats(cd)
	raiseMaxIntPtr(&rep.NRegs, regs)
	raiseMaxIntPtr(&rep.NSpills, spills)
	raiseMaxInt64Ptr(&rep.SharedBytes, smem)
	if cliff := FormatOccupancyCliff(arch, rep.NRegs, rep.SharedBytes, rep.NSpills); cliff != "" {
		rep.OccupancyCliff = cliff
	}
}
