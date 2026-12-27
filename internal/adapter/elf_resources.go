package adapter

import (
	"bytes"
	"debug/elf"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"
)

var (
	reELFRegs = []*regexp.Regexp{
		regexp.MustCompile(`(?i)\.vgpr_count[:\s]+(\d+)`),
		regexp.MustCompile(`(?i)\bNumVgprs[:\s]+(\d+)`),
		regexp.MustCompile(`(?i)\bused\s+(\d+)\s+mtregisters?\b`),
		regexp.MustCompile(`(?i)\bmtreg(?:isters?)?\s*[:=]\s*(\d+)\b`),
	}
	reELFSGPRs = []*regexp.Regexp{
		regexp.MustCompile(`(?i)\.sgpr_count[:\s]+(\d+)`),
		regexp.MustCompile(`(?i)\bNumSgprs[:\s]+(\d+)`),
		regexp.MustCompile(`(?i)\bstreg(?:isters?)?\s*[:=]\s*(\d+)\b`),
	}
	reELFSmem = []*regexp.Regexp{
		regexp.MustCompile(`(?i)\.lds_size[:\s]+(\d+)`),
		regexp.MustCompile(`(?i)\bLDSByteSize[:\s]+(\d+)`),
		regexp.MustCompile(`(?i)\.group_segment_fixed_size[:\s]+(\d+)`),
		regexp.MustCompile(`(?i)\bwsm\s*[:=]\s*(\d+)\b`),
	}
	reELFSpill = []*regexp.Regexp{
		regexp.MustCompile(`(?i)\.scratch_memory_size[:\s]+(\d+)`),
		regexp.MustCompile(`(?i)\bScratchSize[:\s]+(\d+)`),
		regexp.MustCompile(`(?i)\.private_segment_fixed_size[:\s]+(\d+)`),
		regexp.MustCompile(`(?i)\.vgpr_spill_count[:\s]+(\d+)`),
	}
)

// ExtractELFResourceSummary inspects an artifact's sidecar `<artifact>.resources.json` or
// embedded ELF metadata/notes (using stdlib debug/elf, zero external tools) to recover
// register, shared/WSM, and spill counts when compile_cmd stderr omits them.
func ExtractELFResourceSummary(artifactPath string) (regs, sgprs, spills *int, sharedBytes *int64, summary string) {
	if strings.TrimSpace(artifactPath) == "" {
		return nil, nil, nil, nil, ""
	}
	// 1. Check sidecar `<artifact>.resources.json` emitted by polymorphic bridges.
	if raw, err := os.ReadFile(artifactPath + ".resources.json"); err == nil && len(raw) > 0 {
		var sidecar struct {
			MaxRegs         int `json:"max_regs"`
			MaxSGPRs        int `json:"max_sgprs"`
			MaxSMemBytes    int `json:"max_smem_bytes"`
			TotalSpillBytes int `json:"total_spill_bytes"`
		}
		if json.Unmarshal(raw, &sidecar) == nil && (sidecar.MaxRegs > 0 || sidecar.MaxSMemBytes > 0 || sidecar.TotalSpillBytes > 0) {
			if sidecar.MaxRegs > 0 {
				v := sidecar.MaxRegs
				regs = &v
			}
			if sidecar.MaxSGPRs > 0 {
				v := sidecar.MaxSGPRs
				sgprs = &v
			}
			if sidecar.MaxSMemBytes > 0 {
				v := int64(sidecar.MaxSMemBytes)
				sharedBytes = &v
			}
			if sidecar.TotalSpillBytes > 0 {
				v := sidecar.TotalSpillBytes
				spills = &v
			}
			summary = formatResourceSummary(regs, sgprs, sharedBytes, spills)
			return regs, sgprs, spills, sharedBytes, summary
		}
	}

	// 2. Scan embedded ELF metadata/note/rodata sections.
	ef, err := elf.Open(artifactPath)
	if err != nil {
		return nil, nil, nil, nil, ""
	}
	defer ef.Close()

	var textBuf bytes.Buffer
	const maxScanBytes = 512 * 1024
	for _, s := range ef.Sections {
		if s.Type == elf.SHT_NOBITS || s.Size == 0 {
			continue
		}
		low := strings.ToLower(s.Name)
		isMeta := s.Type == elf.SHT_NOTE ||
			strings.Contains(low, "amdgpu") ||
			strings.Contains(low, "maca") ||
			strings.Contains(low, "note") ||
			low == ".comment"
		if !isMeta {
			continue
		}
		if s.Size > uint64(maxScanBytes-textBuf.Len()) {
			continue
		}
		if data, derr := s.Data(); derr == nil {
			textBuf.Write(data)
			textBuf.WriteByte('\n')
		}
		if textBuf.Len() >= maxScanBytes {
			break
		}
	}
	if textBuf.Len() == 0 {
		return nil, nil, nil, nil, ""
	}
	text := sanitizePrintable(textBuf.Bytes())
	maxMatch := func(res []*regexp.Regexp) int {
		best := 0
		for _, re := range res {
			for _, m := range re.FindAllStringSubmatch(text, -1) {
				if len(m) >= 2 {
					if v, perr := strconv.Atoi(m[1]); perr == nil && v > best {
						best = v
					}
				}
			}
		}
		return best
	}
	if v := maxMatch(reELFRegs); v > 0 {
		regs = &v
	}
	if v := maxMatch(reELFSGPRs); v > 0 {
		sgprs = &v
	}
	if v := maxMatch(reELFSmem); v > 0 {
		v64 := int64(v)
		sharedBytes = &v64
	}
	if v := maxMatch(reELFSpill); v > 0 {
		spills = &v
	}
	if regs == nil && sgprs == nil && sharedBytes == nil && spills == nil {
		return nil, nil, nil, nil, ""
	}
	return regs, sgprs, spills, sharedBytes, formatResourceSummary(regs, sgprs, sharedBytes, spills)
}

func sanitizePrintable(raw []byte) string {
	out := make([]byte, len(raw))
	for i, b := range raw {
		if b >= 0x20 && b <= 0x7e || b == '\n' || b == '\t' {
			out[i] = b
		} else {
			out[i] = ' '
		}
	}
	return string(out)
}

func formatResourceSummary(regs, sgprs *int, sharedBytes *int64, spills *int) string {
	var parts []string
	if regs != nil {
		parts = append(parts, fmt.Sprintf("VGPR=%d", *regs))
	}
	if sgprs != nil {
		parts = append(parts, fmt.Sprintf("SGPR=%d", *sgprs))
	}
	if sharedBytes != nil {
		parts = append(parts, fmt.Sprintf("LDS=%dB", *sharedBytes))
	}
	if spills != nil {
		parts = append(parts, fmt.Sprintf("spill=%dB", *spills))
	}
	if len(parts) == 0 {
		return ""
	}
	return "ELF_RESOURCES: " + strings.Join(parts, " ")
}
