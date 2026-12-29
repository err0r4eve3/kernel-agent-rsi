package codeslice

import (
	"path/filepath"
	"regexp"
	"strings"
)

// PatchabilityVerdict classifies whether a profiled GPU kernel maps to editable source.
type PatchabilityVerdict struct {
	Patchable bool   `json:"patchable"`
	Kind      string `json:"kind,omitempty"`
	Reason    string `json:"reason,omitempty"`
}

var (
	inductorKernelRe    = regexp.MustCompile(`(?i)^triton_(?:poi|red|tem|for|per|mm|bmm|unk|nop)_`)
	ckDemangledRe       = regexp.MustCompile(`(?i)(?:^|[^A-Za-z0-9_])ck(?:_tile)?::`)
	ckMangledRe         = regexp.MustCompile(`\d(?:ck_tile|ck)[0-9IE]`)
	cudaVendorKernelRe  = regexp.MustCompile(`^(?:nvjet_|cudnn|cublas|sm[0-9]{2}_xmma|volta_[a-z]+gemm|turing_[a-z]+gemm|ampere_[a-z]+gemm)`)
	commOrRuntimePrimRe = regexp.MustCompile(`(?i)^(?:(?:nccl|rccl|mccl)(?:dev)?kernel|(?:memcpy|memset)\b|(?:cuda|hip|mc)(?:memcpy|memset))`)
)

var generatedCacheMarkers = []string{
	"torchinductor",
	"inductor_cache",
	"torch_compile_cache",
	".triton/cache",
	"triton_cache",
	"__pycache__",
}

var editableSourceExts = map[string]bool{
	".cu": true, ".cuh": true, ".hip": true, ".maca": true,
	".c": true, ".cc": true, ".cpp": true, ".cxx": true,
	".h": true, ".hpp": true, ".hh": true, ".py": true,
}

// ClassifyPatchability applies a filesystem-free gate to rule out precompiled
// vendor assembly or compiler-generated kernels across ROCm, CUDA, and MACA.
func ClassifyPatchability(kernelName, opName, kernelFile string, callStack []string) PatchabilityVerdict {
	raw := strings.TrimSpace(kernelName)
	rawLow := strings.ToLower(raw)
	opLow := strings.ToLower(strings.TrimSpace(opName))

	if strings.HasPrefix(raw, "Cijk_") {
		return PatchabilityVerdict{
			Patchable: false,
			Kind:      "tensile_precompiled",
			Reason:    "Tensile precompiled GEMM (.co assembly)",
		}
	}
	if strings.Contains(opLow, "miopen") || strings.HasPrefix(rawLow, "miopen") {
		return PatchabilityVerdict{
			Patchable: false,
			Kind:      "miopen_precompiled",
			Reason:    "MIOpen precompiled convolution kernel",
		}
	}
	if inductorKernelRe.MatchString(raw) || hasInductorMarker(kernelFile) || anyFrameHasInductor(callStack) {
		return PatchabilityVerdict{
			Patchable: false,
			Kind:      "triton_inductor_generated",
			Reason:    "torch.compile inductor-generated Triton kernel",
		}
	}
	if isCKSymbol(raw) {
		return PatchabilityVerdict{
			Patchable: false,
			Kind:      "rocm_ck_template",
			Reason:    "Composable Kernel template instantiation",
		}
	}
	if strings.Contains(opLow, "cudnn") || strings.Contains(opLow, "cublas") || cudaVendorKernelRe.MatchString(rawLow) {
		return PatchabilityVerdict{
			Patchable: false,
			Kind:      "cuda_vendor_precompiled",
			Reason:    "CUDA vendor precompiled library kernel (cuBLAS/cuDNN/XMMA)",
		}
	}
	if strings.Contains(opLow, "mcblas") || strings.Contains(opLow, "mcdnn") ||
		strings.HasPrefix(rawLow, "mcblas") || strings.HasPrefix(rawLow, "mcdnn") {
		return PatchabilityVerdict{
			Patchable: false,
			Kind:      "maca_vendor_precompiled",
			Reason:    "MACA vendor precompiled library kernel (mcBLAS/mcDNN)",
		}
	}
	if commOrRuntimePrimRe.MatchString(raw) {
		return PatchabilityVerdict{
			Patchable: false,
			Kind:      "runtime_or_comm_primitive",
			Reason:    "runtime memcpy/memset or collective communication primitive",
		}
	}
	return PatchabilityVerdict{Patchable: true}
}

func isCKSymbol(raw string) bool {
	if raw == "" {
		return false
	}
	_, ns, _ := CanonicalKernelSymbol(raw)
	if len(ns) > 0 {
		first := strings.ToLower(ns[0])
		if first == "ck" || first == "ck_tile" {
			return true
		}
	}
	if strings.HasPrefix(raw, "_Z") && len(ns) == 0 {
		return ckMangledRe.MatchString(raw)
	}
	return ckDemangledRe.MatchString(raw)
}

func hasInductorMarker(p string) bool {
	low := strings.ToLower(p)
	return strings.Contains(low, "torchinductor") ||
		strings.Contains(low, "inductor_cache") ||
		strings.Contains(low, "torch_compile_cache")
}

func anyFrameHasInductor(frames []string) bool {
	for _, f := range frames {
		if hasInductorMarker(f) {
			return true
		}
	}
	return false
}

// isEditableSourcePath checks whether a candidate source path represents durable,
// editable kernel source (explicitly allowing legitimate temp workspaces).
func isEditableSourcePath(p string) bool {
	trimmed := strings.TrimSpace(p)
	if trimmed == "" {
		return false
	}
	ext := strings.ToLower(filepath.Ext(trimmed))
	if !editableSourceExts[ext] {
		return false
	}
	if ext == ".py" {
		low := filepath.ToSlash(strings.ToLower(trimmed))
		for _, marker := range generatedCacheMarkers {
			if strings.Contains(low, marker) {
				return false
			}
		}
	}
	return true
}
