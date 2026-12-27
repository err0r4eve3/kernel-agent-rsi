package verify

import "testing"

func TestClassifyArch(t *testing.T) {
	for _, c := range []struct{ name, tag, backend, wave string }{
		{"sm_89", "sm_89", "cuda", "wave32"},
		{"nvidia-l4-sm89", "sm_89", "cuda", "wave32"},
		{"SM-90", "sm_90", "cuda", "wave32"},
		{"rx7900xtx-gfx1100", "gfx1100", "rocm", "wave32"},
		{"gfx942", "gfx942", "rocm", "wave64"},
		{"MXC600-A", "xcore1500", "maca", "wave64"},
		{"maca-c600", "xcore1500", "maca", "wave64"},
		{"c500", "xcore1000", "maca", "wave64"},
		{"mx-smi", "maca", "maca", "wave64"},
		{"nvidia-smi", "cuda", "cuda", "wave32"},
		{"rocm", "rocm", "rocm", ""},
		{"rdna3", "rdna3", "rocm", "wave32"},
		{"unknown-chip", "unknown-chip", "", ""},
		{"", "", "", ""},
	} {
		if tag, backend, wave := CanonicalArchTag(c.name), InferBackendFromArch(c.name), WaveModeTag(c.name); tag != c.tag || backend != c.backend || wave != c.wave {
			t.Errorf("%q: %q %q %q, want %q %q %q", c.name, tag, backend, wave, c.tag, c.backend, c.wave)
		}
	}
	if !SameArch("MXC600", "xcore1500") || SameArch("sm_89", "sm_90") || SameArch("", "") {
		t.Error("SameArch compares spellings instead of chips")
	}
	if !ArchFamilyCovers("rdna3", "gfx1100") || ArchFamilyCovers("rdna3", "gfx942") || !ArchFamilyCovers("cuda", "sm_90") || ArchFamilyCovers("sm_89", "sm_89") {
		t.Error("ArchFamilyCovers has a wrong family")
	}
}
