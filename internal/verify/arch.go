package verify

import (
	"fmt"
	"slices"
	"strings"
	"unicode"
)

// ArchClass is what a hardware name says about the target. ClassifyArch is the only place that reads
// hardware names; compare two names with SameArch, never as strings.
type ArchClass struct {
	Chip      string // canonical chip: "sm_89", "gfx1100", "xcore1500"; "" when the name gives no chip
	Family    string // vendor or generation when the name gives no chip: "maca", "rdna3", "nvidia"
	Backend   string // "cuda", "rocm", "maca", or "" when unknown
	WaveWidth int    // SIMT width in lanes; 0 when the name does not determine it
}

// macaChips maps MetaX product numbers to the offload architecture that the compiler and the hardware
// profiles use.
var macaChips = map[string]string{"c500": "xcore1000", "c550": "xcore1000", "c600": "xcore1500"}

// generations maps the names of a hardware generation to its class and to the chips it covers.
var generations = map[string]struct {
	backend string
	wave    int
	chips   []string // chip prefixes
}{
	"rdna2":     {"rocm", 32, []string{"gfx103"}},
	"rdna3":     {"rocm", 32, []string{"gfx11"}},
	"rdna4":     {"rocm", 32, []string{"gfx12"}},
	"cdna2":     {"rocm", 64, []string{"gfx90a"}},
	"cdna3":     {"rocm", 64, []string{"gfx94"}},
	"ampere":    {"cuda", 32, []string{"sm_80", "sm_86", "sm_87"}},
	"lovelace":  {"cuda", 32, []string{"sm_89"}},
	"hopper":    {"cuda", 32, []string{"sm_90"}},
	"blackwell": {"cuda", 32, []string{"sm_100", "sm_120"}},
	"musa":      {"", 32, nil},
	"hcu":       {"", 64, nil},
	"hygon":     {"", 64, nil},
}

func allDigits(s string) bool {
	return s != "" && strings.IndexFunc(s, func(r rune) bool { return r < '0' || r > '9' }) < 0
}

// ClassifyArch reads a hardware name such as "sm_89", "nvidia-l4-sm89", "rx7900xtx-gfx1100", "MXC600-A",
// "maca-c600", "rdna3" or "nvidia-smi". Chips win over generations, generations over vendors.
func ClassifyArch(name string) ArchClass {
	toks := strings.FieldsFunc(strings.ToLower(name), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
	var vendor, generation ArchClass
	for i, t := range toks {
		if m, ok := strings.CutPrefix(t, "mx"); ok && strings.HasPrefix(m, "c") && len(m) > 1 {
			t = m // MXC600 is the C600
		}
		for product, chip := range macaChips {
			if strings.HasPrefix(t, product) {
				return ArchClass{Chip: chip, Backend: "maca", WaveWidth: 64}
			}
		}
		if num, ok := strings.CutPrefix(t, "xcore"); ok && allDigits(num) {
			return ArchClass{Chip: t, Backend: "maca", WaveWidth: 64}
		}
		if strings.HasPrefix(t, "gfx") && len(t) >= 6 {
			wave := 32
			if strings.HasPrefix(t, "gfx9") {
				wave = 64
			}
			return ArchClass{Chip: t, Backend: "rocm", WaveWidth: wave}
		}
		num, isSM := strings.CutPrefix(t, "sm")
		if isSM && num == "" && i+1 < len(toks) {
			num = toks[i+1]
		}
		if isSM && len(num) >= 2 && allDigits(num) {
			return ArchClass{Chip: "sm_" + num, Backend: "cuda", WaveWidth: 32}
		}
		if g, ok := generations[t]; ok && generation.Family == "" {
			generation = ArchClass{Family: t, Backend: g.backend, WaveWidth: g.wave}
		}
		if vendor.Family != "" {
			continue
		}
		switch {
		case strings.HasPrefix(t, "maca"), strings.HasPrefix(t, "metax"), t == "xcore", t == "mxc",
			t == "mx" && i+1 < len(toks) && toks[i+1] == "smi":
			vendor = ArchClass{Family: "maca", Backend: "maca", WaveWidth: 64}
		case strings.HasPrefix(t, "rocm"), t == "gfx", t == "hip", t == "amd", t == "amdgpu", t == "amdgcn":
			vendor = ArchClass{Family: "rocm", Backend: "rocm"}
		case strings.HasPrefix(t, "rdna"):
			vendor = ArchClass{Family: t, Backend: "rocm", WaveWidth: 32}
		case strings.HasPrefix(t, "cdna"):
			vendor = ArchClass{Family: t, Backend: "rocm", WaveWidth: 64}
		case strings.HasPrefix(t, "cuda"), strings.HasPrefix(t, "nvidia"), strings.HasPrefix(t, "ptx"):
			vendor = ArchClass{Family: "cuda", Backend: "cuda", WaveWidth: 32}
		}
	}
	if generation.Family != "" {
		return generation
	}
	return vendor
}

// CanonicalArchTag returns one spelling per chip or family; a name it does not know comes back lowercased.
func CanonicalArchTag(name string) string {
	c := ClassifyArch(name)
	if c.Chip != "" {
		return c.Chip
	}
	if c.Family != "" {
		return c.Family
	}
	return strings.ToLower(strings.TrimSpace(name))
}

// SameArch reports whether two names mean the same chip, or the same family when neither gives a chip.
func SameArch(a, b string) bool {
	ta := CanonicalArchTag(a)
	return ta != "" && ta == CanonicalArchTag(b)
}

// ArchFamilyCovers reports whether family is a vendor or generation that includes arch, for example
// "rdna3" and "gfx1100".
func ArchFamilyCovers(family, arch string) bool {
	f, a := ClassifyArch(family), ClassifyArch(arch)
	if f.Chip != "" || f.Family == "" {
		return false
	}
	if f.Family == a.Family && a.Chip == "" {
		return true
	}
	if g, ok := generations[f.Family]; ok {
		return a.Chip != "" && slices.ContainsFunc(g.chips, func(p string) bool { return strings.HasPrefix(a.Chip, p) })
	}
	return f.Family == f.Backend && f.Backend == a.Backend
}

// WaveModeTag returns "wave32" or "wave64", or "" when the name does not determine the width.
func WaveModeTag(arch string) string {
	if w := ClassifyArch(arch).WaveWidth; w > 0 {
		return fmt.Sprintf("wave%d", w)
	}
	return ""
}

// InferBackendFromArch maps a hardware name to "cuda", "rocm", "maca", or "" when unknown.
func InferBackendFromArch(archName string) string {
	return ClassifyArch(archName).Backend
}
