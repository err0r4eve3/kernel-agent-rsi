package memory

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// ExportHardwareProfile writes a public-ready JSON snapshot of profile id to outPath,
// scrubbing only secrets from free-text notes/evidence while keeping real hardware numbers intact.
func (s *Store) ExportHardwareProfile(id, outPath string, publicDirs ...string) error {
	p, ok, err := s.GetHardwareProfile(id, publicDirs...)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("hardware profile %q not found", id)
	}
	p = cloneHardwareProfile(p)
	p.Public = true
	p.Schema = HardwareProfileSchema
	p.Fingerprint = normalizeFingerprint(p.Fingerprint)
	if err := s.redactHardwareProfileText(&p); err != nil {
		return err
	}
	syncArchSpecFromMetrics(&p)
	return proc.WriteJSON(outPath, p, 0o644)
}

var (
	kvMetricRe = regexp.MustCompile(`(?i)\b([a-z][a-z0-9_.-]{1,63})\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(GB/s|TB/s|GFLOPS|TFLOPS|KiB|MiB|GiB|bytes|B|cycles|ns|us|ms|MHz|GHz|%|)?`)
)

// knownProbeMetricKeys maps Day-0 probe key aliases into canonical hardware metric keys & units.
var knownProbeMetricKeys = map[string]struct {
	key   string
	unit  string
	scope string
}{
	"num_cus":                     {key: "topology.num_cus", unit: "count", scope: HardwareScopeHardware},
	"num_aps":                     {key: "topology.num_cus", unit: "count", scope: HardwareScopeHardware},
	"cu_count":                    {key: "topology.num_cus", unit: "count", scope: HardwareScopeHardware},
	"warp_size":                   {key: "topology.warp_size", unit: "lanes", scope: HardwareScopeHardware},
	"wave_size":                   {key: "topology.warp_size", unit: "lanes", scope: HardwareScopeHardware},
	"max_threads_per_cu":          {key: "topology.max_threads_per_cu", unit: "threads", scope: HardwareScopeHardware},
	"max_threads_per_ap":          {key: "topology.max_threads_per_cu", unit: "threads", scope: HardwareScopeHardware},
	"max_regs_per_cu":             {key: "topology.max_regs_per_cu", unit: "regs", scope: HardwareScopeHardware},
	"max_shared_mem_per_cu_bytes": {key: "topology.max_shared_mem_per_cu_bytes", unit: "bytes", scope: HardwareScopeHardware},
	"shared_mem_per_block_bytes":  {key: "topology.max_shared_mem_per_cu_bytes", unit: "bytes", scope: HardwareScopeHardware},
	"max_blocks_per_cu":           {key: "topology.max_blocks_per_cu", unit: "blocks", scope: HardwareScopeHardware},
	"l2_cache_bytes":              {key: "cache.l2_bytes", unit: "bytes", scope: HardwareScopeHardware},
	"num_l2_partitions":           {key: "topology.num_l2_partitions", unit: "count", scope: HardwareScopeHardware},
	"l1_latency_cycles":           {key: "latency.vl1_cycles", unit: "cycles", scope: HardwareScopeToolchain},
	"vl1_latency_cycles":          {key: "latency.vl1_cycles", unit: "cycles", scope: HardwareScopeToolchain},
	"l2_latency_cycles":           {key: "latency.l2_cycles", unit: "cycles", scope: HardwareScopeToolchain},
	"hbm_latency_cycles":          {key: "latency.hbm_cycles", unit: "cycles", scope: HardwareScopeToolchain},
	"copy_bandwidth_gbps":         {key: "ceiling.copy_bandwidth_gbps", unit: "GB/s", scope: HardwareScopeToolchain},
	"dram_copy_gbps":              {key: "ceiling.copy_bandwidth_gbps", unit: "GB/s", scope: HardwareScopeToolchain},
	"peak_gflops":                 {key: "ceiling.peak_gflops", unit: "GFLOPS", scope: HardwareScopeToolchain},
	"mma_peak_gflops":             {key: "ceiling.peak_gflops", unit: "GFLOPS", scope: HardwareScopeToolchain},
	"mma_cycles_16x16x16":         {key: "latency.mma_16x16x16_cycles", unit: "cycles", scope: HardwareScopeToolchain},
	"launch_floor_us":             {key: "ceiling.launch_floor_us", unit: "us", scope: HardwareScopeToolchain},
	"global_to_lds_gbps":          {key: "ceiling.global_to_lds_gbps", unit: "GB/s", scope: HardwareScopeToolchain},
	"register_spill_bytes":        {key: "compiler.spill_bytes", unit: "bytes", scope: HardwareScopeToolchain},
}

// ParseProbeOutput extracts structured metrics and findings from Day-0 micro-benchmark stdout
// (JSON arrays/objects or key=value lines from probe_1a/1b/1c).
func ParseProbeOutput(raw string) ([]HardwareMetric, []HardwareFinding) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, nil
	}
	// Try direct JSON array of HardwareMetric.
	if strings.HasPrefix(trimmed, "[") {
		var arr []HardwareMetric
		if err := json.Unmarshal([]byte(trimmed), &arr); err == nil && len(arr) > 0 && arr[0].Key != "" {
			return arr, nil
		}
	}
	// Try JSON object containing metrics/findings or single metric.
	if strings.HasPrefix(trimmed, "{") {
		var bundle struct {
			Metrics  []HardwareMetric  `json:"metrics"`
			Findings []HardwareFinding `json:"findings"`
		}
		if err := json.Unmarshal([]byte(trimmed), &bundle); err == nil && (len(bundle.Metrics) > 0 || len(bundle.Findings) > 0) {
			return bundle.Metrics, bundle.Findings
		}
		var single HardwareMetric
		if err := json.Unmarshal([]byte(trimmed), &single); err == nil && single.Key != "" {
			return []HardwareMetric{single}, nil
		}
	}

	seen := map[string]int{}
	var metrics []HardwareMetric
	var findings []HardwareFinding
	for _, line := range strings.Split(trimmed, "\n") {
		ln := strings.TrimSpace(line)
		if ln == "" {
			continue
		}
		low := strings.ToLower(ln)
		if strings.HasPrefix(low, "finding:") || strings.HasPrefix(low, "quirk:") {
			idx := strings.IndexByte(ln, ':')
			summary := strings.TrimSpace(ln[idx+1:])
			if summary != "" {
				findings = append(findings, HardwareFinding{
					Category: "quirk",
					Summary:  summary,
					Scope:    HardwareScopeToolchain,
					Status:   HardwareStatusVerified,
				})
			}
			continue
		}
		for _, m := range kvMetricRe.FindAllStringSubmatch(ln, -1) {
			rawKey := strings.ToLower(strings.TrimSpace(m[1]))
			spec, ok := knownProbeMetricKeys[rawKey]
			if !ok {
				if !strings.Contains(rawKey, ".") {
					continue
				}
				spec = struct {
					key   string
					unit  string
					scope string
				}{
					key:   rawKey,
					unit:  strings.TrimSpace(m[3]),
					scope: normalizeScope("", rawKey),
				}
			}
			val, err := strconv.ParseFloat(m[2], 64)
			if err != nil || math.IsNaN(val) || math.IsInf(val, 0) {
				continue
			}
			unit := spec.unit
			if unit == "" {
				unit = strings.TrimSpace(m[3])
			}
			hm := HardwareMetric{
				Key:    spec.key,
				Value:  val,
				Unit:   unit,
				Scope:  spec.scope,
				Method: "microbench",
				Status: HardwareStatusVerified,
			}
			if idx, exists := seen[hm.Key]; exists {
				metrics[idx] = hm
			} else {
				seen[hm.Key] = len(metrics)
				metrics = append(metrics, hm)
			}
		}
	}
	return metrics, findings
}

// formatMetric writes a number as a person would: 8388608, not 8.388608e+06.
func formatMetric(v float64) string {
	if a := math.Abs(v); a >= 1 && a < 1e15 {
		return strconv.FormatFloat(v, 'f', -1, 64)
	}
	return strconv.FormatFloat(v, 'g', -1, 64)
}

// CompactSummary renders a deterministic, byte-capped Markdown summary of verified facts
// for APC-stable ImmutablePrefix injection. Refuted entries are omitted; stale entries are
// summarized as a count so the model re-verifies after toolchain upgrades. Limits and findings about the
// chip come before facts about the host, and the last line counts what the cap left out.
func (p HardwareProfile) CompactSummary(maxBytes int) string {
	if maxBytes <= 0 {
		maxBytes = 1200
	}
	var sb strings.Builder
	name := p.Fingerprint.Hardware.DeviceName
	if name == "" {
		name = p.Fingerprint.Hardware.Arch
	}
	if name == "" {
		name = p.ID
	}
	fmt.Fprintf(&sb, "- profile: `%s`", p.ID)
	if name != "" && name != p.ID {
		fmt.Fprintf(&sb, " | device: %s", name)
	}
	if p.Fingerprint.Hardware.Arch != "" {
		fmt.Fprintf(&sb, " | arch: %s", p.Fingerprint.Hardware.Arch)
	}
	if p.Fingerprint.Hardware.Backend != "" {
		fmt.Fprintf(&sb, " | backend: %s", p.Fingerprint.Hardware.Backend)
	}
	if p.Fingerprint.Toolchain.Compiler != "" || p.Fingerprint.Toolchain.CompilerVersion != "" {
		fmt.Fprintf(&sb, " | compiler: %s %s", p.Fingerprint.Toolchain.Compiler, p.Fingerprint.Toolchain.CompilerVersion)
	}
	sb.WriteByte('\n')

	// Lines go in by rank: measured limits, but at most half of the space; findings about the chip; the other
	// chip metrics; facts about the host.
	const (
		rankLimit = iota
		rankFinding
		rankDetail
		rankHost
	)
	type factLine struct {
		rank      int
		key, text string
	}
	var facts []factLine
	staleCount, tentativeCount := 0, 0
	for k, m := range p.Metrics {
		switch m.Status {
		case HardwareStatusVerified:
			line := "- " + k + ": " + formatMetric(m.Value)
			if m.Unit != "" {
				line += " " + m.Unit
			}
			if m.Method != "" {
				line += " (" + m.Method + ")"
			}
			rank := rankDetail
			switch group, _, _ := strings.Cut(k, "."); group {
			case "ceiling", "topology":
				rank = rankLimit
			case "host", "kb":
				rank = rankHost
			}
			facts = append(facts, factLine{rank, k, line + "\n"})
		case HardwareStatusStale:
			staleCount++
		case HardwareStatusTentative:
			tentativeCount++
		}
	}
	for _, f := range p.Findings {
		switch f.Status {
		case HardwareStatusVerified:
			rank, first := rankFinding, "1"
			switch cat := strings.ToLower(f.Category); {
			case strings.Contains(cat, "cliff"), strings.Contains(cat, "capacity"), strings.Contains(cat, "occupancy"):
				first = "0" // where the kernel falls off a limit matters most
			case strings.Contains(cat, "numa"), cat == "storage", cat == "embedding", cat == "retrieval":
				rank = rankHost
			}
			facts = append(facts, factLine{rank, first + f.Category + "\x00" + f.ID,
				fmt.Sprintf("- [%s] %s\n", f.Category, strings.Join(strings.Fields(f.Summary), " "))})
		case HardwareStatusStale:
			staleCount++
		case HardwareStatusTentative:
			tentativeCount++
		}
	}
	sort.Slice(facts, func(i, j int) bool {
		if facts[i].rank != facts[j].rank {
			return facts[i].rank < facts[j].rank
		}
		return facts[i].key < facts[j].key
	})
	footer := func(left int) string {
		out := ""
		if staleCount > 0 {
			out = fmt.Sprintf("- stale_toolchain_entries: %d (re-run microbench/probe after toolchain change)\n", staleCount)
		}
		if tentativeCount > 0 {
			out += fmt.Sprintf("- tentative_entries: %d (not verified; the full profile lists them)\n", tentativeCount)
		}
		if left > 0 {
			out += fmt.Sprintf("- %d more verified entries: raise max_bytes\n", left)
		}
		return out
	}
	room := maxBytes - len(footer(len(facts)))
	hasFindings := slices.ContainsFunc(facts, func(f factLine) bool { return f.rank == rankFinding })
	used := make([]bool, len(facts))
	left := len(facts)
	take := func(rank, limit int) {
		for i, f := range facts {
			if !used[i] && f.rank == rank && sb.Len()+len(f.text) <= limit {
				used[i] = true
				left--
				sb.WriteString(f.text)
			}
		}
	}
	if hasFindings {
		take(rankLimit, room/2)
		take(rankFinding, room)
	}
	for _, rank := range []int{rankLimit, rankFinding, rankDetail, rankHost} {
		take(rank, room)
	}
	if foot := footer(left); sb.Len()+len(foot) <= maxBytes {
		sb.WriteString(foot)
	}
	return verify.ClipHead(strings.TrimSpace(sb.String()), maxBytes)
}
