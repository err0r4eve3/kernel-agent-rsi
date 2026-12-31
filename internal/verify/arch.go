package verify

import (
	"cmp"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"unicode"
)

// IsConcreteArchTag reports whether tag identifies a real hardware architecture rather than an empty or placeholder label.
func IsConcreteArchTag(tag string) bool {
	t := strings.ToLower(strings.TrimSpace(tag))
	return t != "" && t != "unknown" && t != "unknown-arch" && t != "none" && t != "generic"
}

// IsGenericTaskName reports whether name is what any operator's file may be called, so that it names no operator.
func IsGenericTaskName(name string) bool {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "baseline", "reference", "kernel", "solution", "model", "control", "candidate":
		return true
	}
	return false
}

// CanonicalTaskName normalizes a kernel source path or operator name across memory, KB, and store holdout gates.
func CanonicalTaskName(pathOrName string) string {
	raw := strings.TrimSpace(pathOrName)
	if raw == "" {
		return ""
	}
	base := strings.ToLower(filepath.Base(raw))
	stem := strings.TrimSuffix(base, filepath.Ext(base))
	if stem == "" || IsGenericTaskName(stem) {
		if dir := strings.ToLower(filepath.Base(filepath.Dir(raw))); dir != "" && dir != "." && dir != "/" {
			return dir
		}
	}
	return stem
}

// ArchClass is what a hardware name says about the target. ClassifyArch is the only place that reads
// hardware names; compare two names with SameArch, never as strings.
type ArchClass struct {
	Chip      string // canonical chip: "sm_89", "gfx1100", "xcore1500"; "" when the name gives no chip
	Family    string // vendor or generation when the name gives no chip: "maca", "rdna3", "gfx11"; a vendor's unknown product keeps its whole name, "nvidia-a100"
	Backend   string // "cuda", "rocm", "maca", or "" when unknown
	WaveWidth int    // SIMT width in lanes; 0 when the name does not determine it
}

// macaChips maps MetaX product numbers to the offload architecture that the compiler and the hardware
// profiles use.
var macaChips = map[string]string{"c500": "xcore1000", "c550": "xcore1000", "c600": "xcore1500", "n260": "xcore1020"}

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

// vendorWords name a vendor or its tools and no product.
var vendorWords = map[string]bool{
	"maca": true, "metax": true, "xcore": true, "mxc": true, "mx": true,
	"rocm": true, "gfx": true, "hip": true, "amd": true, "amdgpu": true, "amdgcn": true,
	"cuda": true, "nvidia": true, "ptx": true, "smi": true, "gpu": true, "generic": true,
}

// gfxFamily returns the common start of the chips behind a compiler name such as "gfx11", "gfx11xx",
// "gfx9-4-generic" or "gfx10-3-generic", and "" for a chip such as "gfx1100" or "gfx90a".
func gfxFamily(tok, next string) string {
	num := strings.TrimRight(strings.TrimPrefix(tok, "gfx"), "x")
	if len(num) >= 4 || len(num) == 3 && num[0] != '1' {
		return ""
	}
	if len(num) <= 2 && len(next) == 1 && allDigits(next) {
		num += next
	}
	return "gfx" + num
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
		if m, ok := strings.CutPrefix(t, "mx"); ok && (strings.HasPrefix(m, "c") || strings.HasPrefix(m, "n")) && len(m) > 1 {
			t = m // MXC600 is the C600; MXN260 is the N260
		}
		for product, chip := range macaChips {
			if strings.HasPrefix(t, product) {
				return ArchClass{Chip: chip, Backend: "maca", WaveWidth: 64}
			}
		}
		if num, ok := strings.CutPrefix(t, "xcore"); ok && allDigits(num) {
			return ArchClass{Chip: t, Backend: "maca", WaveWidth: 64}
		}
		next := ""
		if i+1 < len(toks) {
			next = toks[i+1]
		}
		if num, ok := strings.CutPrefix(t, "gfx"); ok && num != "" && allDigits(num[:1]) {
			wave := 32
			if num[0] == '9' {
				wave = 64
			}
			family := gfxFamily(t, next)
			if family == "" {
				return ArchClass{Chip: t, Backend: "rocm", WaveWidth: wave}
			}
			if generation.Family == "" {
				generation = ArchClass{Family: family, Backend: "rocm", WaveWidth: wave}
			}
			continue
		}
		num, isSM := strings.CutPrefix(t, "sm")
		if isSM && num == "" {
			num = next
		}
		num = strings.TrimRight(num, "af") // sm_90a is the sm_90 with architecture-specific instructions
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
			t == "mx" && next == "smi":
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
	// Two products of one vendor are different hardware, also when their chips are not known here.
	if vendor.Backend != "" && vendor.Family == vendor.Backend && slices.ContainsFunc(toks, func(t string) bool { return !vendorWords[t] }) {
		vendor.Family = strings.Join(toks, "-")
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
	chips := generations[f.Family].chips
	switch {
	case f.Family == "gfx94":
		chips = []string{"gfx94", "gfx95"} // gfx9-4-generic code also runs on the gfx950
	case strings.HasPrefix(f.Family, "gfx"):
		chips = []string{f.Family}
	}
	name := cmp.Or(a.Chip, a.Family)
	if slices.ContainsFunc(chips, func(p string) bool { return strings.HasPrefix(name, p) }) {
		return true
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

// IsRestrictedArch reports whether a label carries an explicit NDA/private opt-in marker
// ("nda-private" / "restricted-private"). All hardware architectures (CUDA sm_*, ROCm gfx*,
// MACA C500/C550/C600/N260 xcore1000/xcore1020/xcore1500, CPU) are public once host paths,
// credentials, and personal SSH aliases are sanitized.
func IsRestrictedArch(name string) bool {
	low := strings.ToLower(strings.TrimSpace(name))
	return strings.Contains(low, "nda-private") || strings.Contains(low, "restricted-private")
}
