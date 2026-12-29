package verify

import "testing"

func TestClassifyArch(t *testing.T) {
	for _, c := range []struct{ name, tag, backend, wave string }{
		{"sm_89", "sm_89", "cuda", "wave32"},
		{"nvidia-l4-sm89", "sm_89", "cuda", "wave32"},
		{"SM-90", "sm_90", "cuda", "wave32"},
		{"rx7900xtx-gfx1100", "gfx1100", "rocm", "wave32"},
		{"gfx1100", "gfx1100", "rocm", "wave32"},
		{"rocm-radeon", "rocm-radeon", "rocm", ""},
		{"metax-c500", "xcore1000", "maca", "wave64"},
		{"cpu-arm64", "cpu-arm64", "", ""},
		{"gfx942", "gfx942", "rocm", "wave64"},
		{"MXC600-A", "xcore1500", "maca", "wave64"},
		{"maca-c600", "xcore1500", "maca", "wave64"},
		{"c500", "xcore1000", "maca", "wave64"},
		{"MetaX N260", "xcore1020", "maca", "wave64"},
		{"MXN260", "xcore1020", "maca", "wave64"},
		{"xcore1020", "xcore1020", "maca", "wave64"},
		{"mx-smi", "maca", "maca", "wave64"},
		{"nvidia-smi", "cuda", "cuda", "wave32"},
		{"rocm", "rocm", "rocm", ""},
		{"rdna3", "rdna3", "rocm", "wave32"},
		{"sm_90a", "sm_90", "cuda", "wave32"},
		{"sm100a", "sm_100", "cuda", "wave32"},
		{"gfx90a", "gfx90a", "rocm", "wave64"},
		{"gfx11", "gfx11", "rocm", "wave32"},
		{"gfx11xx", "gfx11", "rocm", "wave32"},
		{"gfx11-generic", "gfx11", "rocm", "wave32"},
		{"gfx9-4-generic", "gfx94", "rocm", "wave64"},
		{"gfx10-3-generic", "gfx103", "rocm", "wave32"},
		{"gfx11-generic gfx1100", "gfx1100", "rocm", "wave32"},
		{"NVIDIA A100", "nvidia-a100", "cuda", "wave32"},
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
	for _, name := range []string{"wave32", "warp32", "unknown-chip"} {
		if c := ClassifyArch(name); c != (ArchClass{}) {
			t.Errorf("%q names no hardware, but is classified as %+v", name, c)
		}
	}
	for _, c := range []struct {
		a, b string
		same bool
	}{
		{"nvidia-a100", "nvidia-h100", false},
		{"nvidia-a100", "nvidia", false},
		{"amd-mi300x", "amd-mi250", false},
		{"nvidia-a100", "NVIDIA A100", true},
		{"nvidia", "cuda", true},
		{"nvidia-smi", "cuda", true},
		{"mx-smi", "metax", true},
	} {
		if SameArch(c.a, c.b) != c.same {
			t.Errorf("SameArch(%q, %q) = %v", c.a, c.b, !c.same)
		}
	}
	for _, c := range []struct {
		family, arch string
		covers       bool
	}{
		{"gfx11", "gfx1100", true},
		{"gfx11-generic", "gfx1201", false},
		{"gfx9-4-generic", "gfx950", true},
		{"gfx9-4-generic", "gfx90a", false},
		{"rdna3", "gfx11-generic", true},
		{"rocm", "gfx11", true},
		{"nvidia", "nvidia-a100", true},
		{"nvidia-a100", "nvidia-h100", false},
		{"nvidia-a100", "sm_90", false},
	} {
		if ArchFamilyCovers(c.family, c.arch) != c.covers {
			t.Errorf("ArchFamilyCovers(%q, %q) = %v", c.family, c.arch, !c.covers)
		}
	}
	if !ArchFamilyCovers("rdna3", "gfx1100") || ArchFamilyCovers("rdna3", "gfx942") || !ArchFamilyCovers("cuda", "sm_90") || ArchFamilyCovers("sm_89", "sm_89") {
		t.Error("ArchFamilyCovers has a wrong family")
	}
}

func TestIsRestrictedArch(t *testing.T) {
	for _, pub := range []string{"xcore1000", "xcore1020", "xcore1500", "MetaX N260", "MXC600-A", "c500", "c600", "maca", "gfx1100", "sm_89", "sm_80", ""} {
		if IsRestrictedArch(pub) {
			t.Errorf("IsRestrictedArch(%q) = true, want false (public)", pub)
		}
	}
	for _, priv := range []string{"nda-private", "restricted-private"} {
		if !IsRestrictedArch(priv) {
			t.Errorf("IsRestrictedArch(%q) = false, want true (restricted)", priv)
		}
	}
}
