package verify

import "strings"

// IsCompiledSourceExt tells whether ext, with its dot, names a C, CUDA, HIP or MACA file that a compiler takes as input.
func IsCompiledSourceExt(ext string) bool {
	switch strings.ToLower(strings.TrimSpace(ext)) {
	case ".cu", ".hip", ".maca", ".c", ".cc", ".cpp", ".cxx":
		return true
	}
	return false
}

// IsKernelSourceExt tells whether ext names a file that can hold kernel code: a compiled source, one of its headers,
// or a Python file.
func IsKernelSourceExt(ext string) bool {
	switch strings.ToLower(strings.TrimSpace(ext)) {
	case ".py", ".h", ".hh", ".hpp", ".cuh":
		return true
	}
	return IsCompiledSourceExt(ext)
}
