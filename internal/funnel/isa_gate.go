package funnel

import (
	"bytes"
	"context"
	"crypto/sha256"
	"debug/elf"
	"debug/macho"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	defaultMaxSpillDeltaBytes    int64   = 256
	defaultOccupancyCliffDropPct float64 = 20.0
	machoPureInstructionsFlag    uint32  = 0x80000000
	disasmTimeout                        = 10 * time.Second
)

// ISAGateConfig controls post-compile canonical ISA no-op and resource-cliff gating.
type ISAGateConfig struct {
	MaxSpillDeltaBytes    int64   `json:"max_spill_delta_bytes,omitempty"`
	OccupancyCliffDropPct float64 `json:"occupancy_cliff_drop_pct,omitempty"`
	BlockOnOccupancyCliff bool    `json:"block_on_occupancy_cliff,omitempty"`
	ThreadsPerBlock       *uint64 `json:"threads_per_block,omitempty"`
	PreferDisasm          bool    `json:"prefer_disasm,omitempty"`
}

func (c ISAGateConfig) normalized() ISAGateConfig {
	if c.MaxSpillDeltaBytes <= 0 {
		c.MaxSpillDeltaBytes = defaultMaxSpillDeltaBytes
	}
	if c.OccupancyCliffDropPct <= 0 {
		c.OccupancyCliffDropPct = defaultOccupancyCliffDropPct
	}
	return c
}

var (
	reLaunchBounds = regexp.MustCompile(`__launch_bounds__\(\s*(\d+)`)
	reMaxNTID      = regexp.MustCompile(`\.maxntid\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?`)
	reNumWarps     = regexp.MustCompile(`num_warps\s*[=:]\s*(\d+)`)
	reBlockThreads = regexp.MustCompile(`\bBLOCK_THREADS\s*[=:]\s*(\d+)`)
)

// InferThreadsPerBlock determines the CTA thread count used for compile-time occupancy cliff checks.
// Precedence: explicit (>0) -> compilerLog/src directives -> standard 4-warp fallback when arch is known.
func InferThreadsPerBlock(src, compilerLog string, arch *verify.ArchSpec, explicit *uint64) *uint64 {
	if explicit != nil && *explicit > 0 {
		v := *explicit
		return &v
	}
	warpSize := uint64(32)
	if arch != nil && arch.WarpSize != nil && *arch.WarpSize > 0 {
		warpSize = *arch.WarpSize
	}
	parsePositive := func(s string) (uint64, bool) {
		n, err := strconv.ParseUint(s, 10, 64)
		return n, err == nil && n > 0
	}
	for _, text := range []string{compilerLog, src} {
		if text == "" {
			continue
		}
		if m := reMaxNTID.FindStringSubmatch(text); len(m) >= 2 {
			total := uint64(1)
			ok := true
			for _, g := range m[1:] {
				if g == "" {
					continue
				}
				d, dok := parsePositive(g)
				if !dok {
					ok = false
					break
				}
				total *= d
			}
			if ok && total > 0 {
				return &total
			}
		}
		if m := reLaunchBounds.FindStringSubmatch(text); len(m) >= 2 {
			if n, ok := parsePositive(m[1]); ok {
				return &n
			}
		}
		if m := reBlockThreads.FindStringSubmatch(text); len(m) >= 2 {
			if n, ok := parsePositive(m[1]); ok {
				return &n
			}
		}
		if m := reNumWarps.FindStringSubmatch(text); len(m) >= 2 {
			if nw, ok := parsePositive(m[1]); ok {
				n := nw * warpSize
				return &n
			}
		}
	}
	if arch != nil {
		v := 4 * warpSize
		return &v
	}
	return nil
}

// ISACaseCheck captures per-case canonical instruction comparison between control and candidate.
type ISACaseCheck struct {
	Case              int    `json:"case"`
	Comparable        bool   `json:"comparable"`
	CanonicalSame     bool   `json:"canonical_same"`
	Method            string `json:"method,omitempty"`
	ControlHash       string `json:"control_hash,omitempty"`
	CandidateHash     string `json:"candidate_hash,omitempty"`
	ControlArtifact   string `json:"control_artifact,omitempty"`
	CandidateArtifact string `json:"candidate_artifact,omitempty"`
}

// ResourceFinding reports a single pre-GPU register-spill or residency-cliff finding.
type ResourceFinding struct {
	Code     string `json:"code"`
	Severity string `json:"severity"` // warn | block
	Message  string `json:"message"`
}

// ISAGateReport summarizes the post-compile canonical ISA and resource-cliff pre-gate.
type ISAGateReport struct {
	NoOp          bool                       `json:"noop"`
	Method        string                     `json:"method,omitempty"`
	CanonicalHash string                     `json:"canonical_hash,omitempty"`
	Action        string                     `json:"action"` // pass | warn | block
	Blocked       bool                       `json:"blocked"`
	Summary       string                     `json:"summary,omitempty"`
	Warnings      []string                   `json:"warnings,omitempty"`
	Findings      []ResourceFinding          `json:"findings,omitempty"`
	Cases         []ISACaseCheck             `json:"cases,omitempty"`
	ResourceDiff  *verify.ResourceDiffReport `json:"resource_diff,omitempty"`
}

func (r ISAGateReport) Reasons() []string {
	var out []string
	for _, f := range r.Findings {
		if f.Message != "" {
			out = append(out, f.Message)
		}
	}
	return out
}

// FindArtifactInCache locates the compiled artifact produced by adapter-cmd for a case.
func FindArtifactInCache(cacheDir string, caseID int) string {
	if strings.TrimSpace(cacheDir) == "" {
		return ""
	}
	candidates := []string{
		filepath.Join(cacheDir, fmt.Sprintf("kernel_case_%d", caseID)),
		filepath.Join(cacheDir, fmt.Sprintf("kernel_case_%d.so", caseID)),
		filepath.Join(cacheDir, fmt.Sprintf("kernel_case_%d.pyd", caseID)),
		filepath.Join(cacheDir, "kernel_shared"),
		filepath.Join(cacheDir, "kernel_shared.so"),
		filepath.Join(cacheDir, "kernel_shared.pyd"),
	}
	for _, p := range candidates {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	entries, err := os.ReadDir(cacheDir)
	if err != nil {
		return ""
	}
	var fallback []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if name == "ref_bin" || strings.HasSuffix(name, ".lock") || strings.HasSuffix(name, ".ok") || strings.HasSuffix(name, ".karsi-stamp") || strings.HasSuffix(name, ".oracle.json") {
			continue
		}
		ext := strings.ToLower(filepath.Ext(name))
		switch ext {
		case ".ptx", ".hsaco", ".cubin", ".o", ".so", ".ll", ".mir", ".s", ".amdgcn":
			fallback = append(fallback, filepath.Join(cacheDir, name))
		}
	}
	sort.Strings(fallback)
	if len(fallback) > 0 {
		return fallback[0]
	}
	return ""
}

// CompareCaseArtifacts hashes canonical ISA bytes from control and candidate cache artifacts.
func CompareCaseArtifacts(ctrlCacheDir, candCacheDir string, caseID int, cfg ISAGateConfig) ISACaseCheck {
	ctrlArt := FindArtifactInCache(ctrlCacheDir, caseID)
	candArt := FindArtifactInCache(candCacheDir, caseID)
	chk := ISACaseCheck{
		Case:              caseID,
		ControlArtifact:   ctrlArt,
		CandidateArtifact: candArt,
	}
	if ctrlArt == "" || candArt == "" {
		return chk
	}
	ch, cm, err := ExtractCanonicalISA(ctrlArt, cfg.PreferDisasm)
	if err != nil {
		return chk
	}
	dh, dm, err := ExtractCanonicalISA(candArt, cfg.PreferDisasm)
	if err != nil {
		return chk
	}
	chk.Comparable = true
	chk.ControlHash = ch
	chk.CandidateHash = dh
	if cm == dm {
		chk.Method = cm
	} else {
		chk.Method = cm + "/" + dm
	}
	chk.CanonicalSame = cm == dm && ch != "" && ch == dh
	return chk
}

// ExtractCanonicalISA computes a SHA-256 over canonicalized instructions/code sections.
// Pure-Go parsers handle ELF/HSACO/cubin (.text / SHF_EXECINSTR), Mach-O (__TEXT,__text),
// and textual PTX/LLVM-IR/MIR/AMDGCN/asm; optional disassembler fallback delegates via internal/proc.
func ExtractCanonicalISA(path string, preferDisasm bool) (hashHex string, method string, err error) {
	if _, serr := os.Stat(path); serr != nil {
		return "", "", serr
	}
	if !preferDisasm {
		if h, ok := extractELFTextHash(path); ok {
			return h, "elf-text", nil
		}
		if h, ok := extractMachOTextHash(path); ok {
			return h, "macho-text", nil
		}
		if h, m, ok := extractTextualISAHash(path); ok {
			return h, m, nil
		}
	}
	if h, m, ok := extractViaDisassembler(path); ok {
		return h, m, nil
	}
	if preferDisasm {
		if h, ok := extractELFTextHash(path); ok {
			return h, "elf-text", nil
		}
		if h, ok := extractMachOTextHash(path); ok {
			return h, "macho-text", nil
		}
		if h, m, ok := extractTextualISAHash(path); ok {
			return h, m, nil
		}
	}
	b, rerr := os.ReadFile(path)
	if rerr != nil {
		return "", "", rerr
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), "raw-sha256", nil
}

func extractELFTextHash(path string) (string, bool) {
	f, err := elf.Open(path)
	if err != nil {
		return "", false
	}
	defer f.Close()
	type secBlob struct {
		name string
		data []byte
	}
	var blobs, fatbins []secBlob
	for _, s := range f.Sections {
		if s == nil || s.Type == elf.SHT_NOBITS {
			continue
		}
		if strings.Contains(strings.ToLower(s.Name), "fatbin") {
			if data, rerr := s.Data(); rerr == nil && len(data) > 0 {
				fatbins = append(fatbins, secBlob{name: s.Name, data: data})
			}
			continue
		}
		isCode := (s.Flags&elf.SHF_EXECINSTR != 0) || s.Name == ".text" || strings.HasPrefix(s.Name, ".text.")
		if !isCode {
			continue
		}
		data, rerr := s.Data()
		if rerr != nil {
			continue
		}
		blobs = append(blobs, secBlob{name: s.Name, data: data})
	}
	if len(fatbins) > 0 {
		// Host-wrapped GPU executables (.mc_fatbin, .nv_fatbin, .hip_fatbin) must hash BOTH
		// host .text (launch dimensions, stream topology, host code) and embedded device fatbins.
		blobs = append(blobs, fatbins...)
	}
	if len(blobs) == 0 {
		return "", false
	}
	sort.Slice(blobs, func(i, j int) bool { return blobs[i].name < blobs[j].name })
	h := sha256.New()
	for _, b := range blobs {
		fmt.Fprintf(h, "elf:%s:%d\x00", b.name, len(b.data))
		h.Write(b.data)
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil)), true
}

// CodeSize returns the bytes of machine code in a compiled ELF or Mach-O artifact. In a host program that
// embeds GPU code, such as the output of nvcc or hipcc, only the GPU code counts. ok is false for any other
// file, for example textual IR.
func CodeSize(path string) (size uint64, ok bool) {
	if path == "" {
		return 0, false
	}
	if f, err := elf.Open(path); err == nil {
		defer f.Close()
		var device uint64
		for _, s := range f.Sections {
			if strings.Contains(strings.ToLower(s.Name), "fatbin") && s.Type != elf.SHT_NOBITS {
				device += s.Size
			}
			if s.Type != elf.SHT_NOBITS && (s.Flags&elf.SHF_EXECINSTR != 0 || s.Name == ".text" || strings.HasPrefix(s.Name, ".text.")) {
				size += s.Size
			}
		}
		if device > 0 {
			size = device
		}
		return size, size > 0
	}
	if f, err := macho.Open(path); err == nil {
		defer f.Close()
		if s := f.Section("__text"); s != nil {
			return s.Size, s.Size > 0
		}
	}
	return 0, false
}

// DeviceKernelSizes returns the code bytes of each GPU kernel that a JIT compiler such as Triton left below
// dir. Of several specializations of one kernel, the largest counts.
func DeviceKernelSizes(dir string) map[string]uint64 {
	out := make(map[string]uint64)
	_ = filepath.WalkDir(dir, func(path string, e os.DirEntry, err error) error {
		if err != nil || e.IsDir() {
			return nil // an unreadable part has no kernels to compare
		}
		ext := filepath.Ext(path)
		if ext != ".hsaco" && ext != ".cubin" {
			return nil
		}
		if n, ok := CodeSize(path); ok {
			name := strings.TrimSuffix(filepath.Base(path), ext)
			out[name] = max(out[name], n)
		}
		return nil
	})
	return out
}

func extractMachOTextHash(path string) (string, bool) {
	hashFile := func(f *macho.File) (string, bool) {
		type secBlob struct {
			key  string
			data []byte
		}
		var blobs []secBlob
		for _, s := range f.Sections {
			if s == nil {
				continue
			}
			isCode := s.Name == "__text" || (s.Seg == "__TEXT" && (s.Flags&machoPureInstructionsFlag != 0))
			if !isCode {
				continue
			}
			data, rerr := s.Data()
			if rerr != nil {
				continue
			}
			blobs = append(blobs, secBlob{key: s.Seg + "," + s.Name, data: data})
		}
		if len(blobs) == 0 {
			return "", false
		}
		sort.Slice(blobs, func(i, j int) bool { return blobs[i].key < blobs[j].key })
		h := sha256.New()
		for _, b := range blobs {
			fmt.Fprintf(h, "macho:%s:%d\x00", b.key, len(b.data))
			h.Write(b.data)
			h.Write([]byte{0})
		}
		return hex.EncodeToString(h.Sum(nil)), true
	}

	if f, err := macho.Open(path); err == nil {
		defer f.Close()
		return hashFile(f)
	}
	if ff, err := macho.OpenFat(path); err == nil {
		defer ff.Close()
		h := sha256.New()
		matched := 0
		for _, a := range ff.Arches {
			if sh, ok := hashFile(a.File); ok {
				fmt.Fprintf(h, "arch:%d:%d:%s\x00", a.Cpu, a.SubCpu, sh)
				matched++
			}
		}
		if matched > 0 {
			return hex.EncodeToString(h.Sum(nil)), true
		}
	}
	return "", false
}

var (
	blockCommentRe = regexp.MustCompile(`(?s)/\*.*?\*/`)
	dbgTagRe       = regexp.MustCompile(`,?\s*!dbg\s+!\d+`)
	disasmAddrRe   = regexp.MustCompile(`^\s*(?:0x)?[0-9a-fA-F]+:\s*`)
	sassOffsetRe   = regexp.MustCompile(`/\*\s*[0-9a-fA-Fx]+\s*\*/`)
	wsCollapseRe   = regexp.MustCompile(`[ \t]+`)
)

func extractTextualISAHash(path string) (string, string, bool) {
	raw, err := os.ReadFile(path)
	if err != nil || len(raw) == 0 || bytes.IndexByte(raw, 0) >= 0 {
		return "", "", false
	}
	text := string(raw)
	ext := strings.ToLower(filepath.Ext(path))
	method := ""
	switch ext {
	case ".ptx":
		method = "ptx-canonical"
	case ".mir", ".ll":
		method = "mir-canonical"
	case ".s", ".asm", ".amdgcn":
		method = "asm-canonical"
	default:
		sample := text
		if len(sample) > 4096 {
			sample = sample[:4096]
		}
		switch {
		case strings.Contains(sample, ".version ") && strings.Contains(sample, ".target "):
			method = "ptx-canonical"
		case strings.Contains(sample, ".visible .entry ") || strings.Contains(sample, ".entry "):
			method = "ptx-canonical"
		case strings.Contains(sample, "; ModuleID") || (strings.Contains(sample, "define ") && strings.Contains(sample, "ret ")):
			method = "mir-canonical"
		case strings.HasPrefix(strings.TrimSpace(sample), "---") && strings.Contains(sample, "body:"):
			method = "mir-canonical"
		default:
			return "", "", false
		}
	}
	canon := CanonicalizeTextualISA(text)
	if canon == "" {
		return "", "", false
	}
	sum := sha256.Sum256([]byte(method + "\x00" + canon))
	return hex.EncodeToString(sum[:]), method, true
}

// CanonicalizeTextualISA strips comments, debug/source metadata directives, blank lines,
// and horizontal whitespace variance from PTX, LLVM IR, MIR, AMDGCN, or assembly text.
func CanonicalizeTextualISA(text string) string {
	clean := blockCommentRe.ReplaceAllString(text, "")
	var out []string
	for _, rawLine := range strings.Split(clean, "\n") {
		line := rawLine
		if idx := strings.Index(line, "//"); idx >= 0 {
			line = line[:idx]
		}
		if idx := strings.IndexByte(line, ';'); idx >= 0 {
			line = line[:idx]
		}
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		low := strings.ToLower(line)
		if strings.HasPrefix(line, "#") ||
			strings.HasPrefix(low, ".file ") ||
			strings.HasPrefix(low, ".loc ") ||
			strings.HasPrefix(low, ".ident ") ||
			strings.HasPrefix(low, ".section .debug") ||
			strings.HasPrefix(low, ".section .note") ||
			strings.HasPrefix(low, ".section .comment") ||
			strings.HasPrefix(low, "source_filename =") ||
			strings.HasPrefix(low, "metadata_version") {
			continue
		}
		line = dbgTagRe.ReplaceAllString(line, "")
		line = wsCollapseRe.ReplaceAllString(line, " ")
		line = strings.TrimSpace(line)
		if line != "" {
			out = append(out, line)
		}
	}
	return strings.Join(out, "\n")
}

func findExecutableInPath(name string) (string, bool) {
	for _, dir := range filepath.SplitList(os.Getenv("PATH")) {
		if dir == "" {
			continue
		}
		cand := filepath.Join(dir, name)
		if st, err := os.Stat(cand); err == nil && !st.IsDir() && st.Mode()&0o111 != 0 {
			return cand, true
		}
	}
	return "", false
}

func extractViaDisassembler(path string) (string, string, bool) {
	if cu, ok := findExecutableInPath("cuobjdump"); ok {
		ext := strings.ToLower(filepath.Ext(path))
		if ext == ".cubin" || ext == ".fatbin" || ext == ".so" {
			if out, rerr := runDisasm(cu, "--dump-sass", path); rerr == nil && len(out) > 0 {
				if canon := canonicalizeDisasm(string(out)); canon != "" {
					sum := sha256.Sum256([]byte("cuobjdump-sass\x00" + canon))
					return hex.EncodeToString(sum[:]), "cuobjdump-sass", true
				}
			}
		}
	}
	if od, ok := findExecutableInPath("objdump"); ok {
		if out, rerr := runDisasm(od, "-d", path); rerr == nil && len(out) > 0 {
			if canon := canonicalizeDisasm(string(out)); canon != "" {
				sum := sha256.Sum256([]byte("objdump-disasm\x00" + canon))
				return hex.EncodeToString(sum[:]), "objdump-disasm", true
			}
		}
	}
	return "", "", false
}

func runDisasm(bin string, args ...string) ([]byte, error) {
	res, err := proc.RunIsolated(context.Background(), proc.RunOptions{
		Command: append([]string{bin}, args...),
		Timeout: disasmTimeout,
	})
	if err != nil {
		return nil, err
	}
	return res.Stdout, nil
}

func canonicalizeDisasm(text string) string {
	var out []string
	for _, rawLine := range strings.Split(text, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		low := strings.ToLower(line)
		if strings.Contains(low, "file format ") || strings.HasPrefix(low, "disassembly of section ") {
			continue
		}
		line = sassOffsetRe.ReplaceAllString(line, "")
		line = disasmAddrRe.ReplaceAllString(line, "")
		if idx := strings.Index(line, "//"); idx >= 0 {
			line = line[:idx]
		}
		if idx := strings.IndexByte(line, ';'); idx >= 0 {
			line = line[:idx]
		}
		line = wsCollapseRe.ReplaceAllString(line, " ")
		line = strings.TrimSpace(line)
		if line != "" {
			out = append(out, line)
		}
	}
	return strings.Join(out, "\n")
}

// EvaluateResourceCliff checks ResourceDiff against ArchSpec for spill explosions and
// shared/LDS residency cliffs, returning a structured pass/warn/block decision.
func EvaluateResourceCliff(rd *verify.ResourceDiffReport, arch *verify.ArchSpec, cfg ISAGateConfig) ISAGateReport {
	cfg = cfg.normalized()
	rep := ISAGateReport{
		Action:       "pass",
		ResourceDiff: rd,
	}
	if rd == nil {
		return rep
	}
	addFinding := func(code, severity, msg string) {
		rep.Findings = append(rep.Findings, ResourceFinding{Code: code, Severity: severity, Message: msg})
		if severity == "block" {
			rep.Blocked = true
			rep.Action = "block"
		} else {
			rep.Warnings = append(rep.Warnings, msg)
			if rep.Action == "pass" {
				rep.Action = "warn"
			}
		}
	}

	if rd.DeltaSpillBytes >= cfg.MaxSpillDeltaBytes {
		addFinding("spill_cliff", "block", fmt.Sprintf(
			"register spill jumped by +%dB (%dB -> %dB, threshold %dB)",
			rd.DeltaSpillBytes, rd.ControlSpillBytes, rd.CandidateSpillBytes, cfg.MaxSpillDeltaBytes,
		))
	} else if rd.RegressedSpill || rd.DeltaSpillBytes > 0 {
		addFinding("spill_increase", "warn", fmt.Sprintf(
			"register spill increased by %+dB (%dB -> %dB)",
			rd.DeltaSpillBytes, rd.ControlSpillBytes, rd.CandidateSpillBytes,
		))
	}

	if arch != nil && arch.MaxSharedMemPerCUBytes != nil && *arch.MaxSharedMemPerCUBytes > 0 {
		limit := *arch.MaxSharedMemPerCUBytes
		if rd.CandidateSmemBytes > limit {
			addFinding("smem_exceeds_cu_limit", "block", fmt.Sprintf(
				"shared/LDS memory %dB exceeds CU limit %dB",
				rd.CandidateSmemBytes, limit,
			))
		} else if rd.CandidateSmemBytes > uint64(float64(limit)*0.85) && rd.CandidateSmemBytes > rd.ControlSmemBytes {
			addFinding("smem_near_cu_limit", "warn", fmt.Sprintf(
				"shared/LDS memory %dB exceeds 85%% of CU limit %dB (%dB -> %dB)",
				rd.CandidateSmemBytes, limit, rd.ControlSmemBytes, rd.CandidateSmemBytes,
			))
		}
	}

	if rd.CandidateResidentCTAs != nil && *rd.CandidateResidentCTAs == 0 {
		addFinding("zero_resident_ctas", "block", "candidate drops resident CTAs per CU to 0")
	} else if rd.ControlResidentCTAs != nil && rd.CandidateResidentCTAs != nil && *rd.CandidateResidentCTAs < *rd.ControlResidentCTAs {
		if rd.CandidateSmemBytes > rd.ControlSmemBytes {
			sev := "warn"
			if cfg.BlockOnOccupancyCliff {
				sev = "block"
			}
			addFinding("smem_residency_cliff", sev, fmt.Sprintf(
				"shared/LDS growth (%dB -> %dB) reduced resident CTAs/CU (%d -> %d)",
				rd.ControlSmemBytes, rd.CandidateSmemBytes, *rd.ControlResidentCTAs, *rd.CandidateResidentCTAs,
			))
		} else {
			addFinding("residency_drop", "warn", fmt.Sprintf(
				"resident CTAs/CU dropped (%d -> %d)",
				*rd.ControlResidentCTAs, *rd.CandidateResidentCTAs,
			))
		}
	}
	if rd.DeltaOccupancyPct != nil && *rd.DeltaOccupancyPct <= -cfg.OccupancyCliffDropPct {
		sev := "warn"
		if cfg.BlockOnOccupancyCliff {
			sev = "block"
		}
		addFinding("occupancy_cliff", sev, fmt.Sprintf(
			"occupancy dropped %.1fpp (threshold -%.1fpp)",
			*rd.DeltaOccupancyPct, cfg.OccupancyCliffDropPct,
		))
	} else if rd.RegressedOccupancy && rep.Action == "pass" {
		addFinding("occupancy_regressed", "warn", "candidate regressed theoretical occupancy")
	}

	if len(rep.Findings) > 0 {
		rep.Summary = strings.Join(rep.Reasons(), "; ")
	}
	return rep
}
