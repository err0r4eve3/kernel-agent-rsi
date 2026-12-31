package verify

import "testing"

func TestSourceExtsCoverEveryBackend(t *testing.T) {
	t.Parallel()
	for ext, want := range map[string][2]bool{ // kernel source, compiled source
		".cu": {true, true}, ".HIP": {true, true}, ".maca": {true, true}, ".cxx": {true, true},
		".hh": {true, false}, ".cuh": {true, false}, ".py": {true, false}, ".json": {false, false}, "": {false, false},
	} {
		if got := [2]bool{IsKernelSourceExt(ext), IsCompiledSourceExt(ext)}; got != want {
			t.Errorf("%q: got %v, want %v", ext, got, want)
		}
	}
}
