package memory

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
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
	for k, m := range p.Metrics {
		if m.Notes != "" {
			red, err := s.redactFreeText(m.Notes)
			if err != nil {
				return err
			}
			m.Notes = red
		}
		p.Metrics[k] = m
	}
	for i := range p.Findings {
		if p.Findings[i].Summary != "" {
			red, err := s.redactFreeText(p.Findings[i].Summary)
			if err != nil {
				return err
			}
			p.Findings[i].Summary = red
		}
		if p.Findings[i].Evidence != "" {
			red, err := s.redactFreeText(p.Findings[i].Evidence)
			if err != nil {
				return err
			}
			p.Findings[i].Evidence = red
		}
	}
	syncArchSpecFromMetrics(&p)
	raw, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	return proc.WriteFileAtomic(outPath, append(raw, '\n'), 0o644)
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

// CompactSummary renders a deterministic, byte-capped Markdown summary of verified facts
// for APC-stable ImmutablePrefix injection. Refuted entries are omitted; stale entries are
// summarized as a count so the model re-verifies after toolchain upgrades.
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

	var metricKeys []string
	staleCount := 0
	for k, m := range p.Metrics {
		switch m.Status {
		case HardwareStatusVerified:
			metricKeys = append(metricKeys, k)
		case HardwareStatusStale:
			staleCount++
		}
	}
	sort.Strings(metricKeys)
	for _, k := range metricKeys {
		m := p.Metrics[k]
		line := fmt.Sprintf("- %s: %g", k, m.Value)
		if m.Unit != "" {
			line += " " + m.Unit
		}
		if m.Method != "" {
			line += " (" + m.Method + ")"
		}
		line += "\n"
		if sb.Len()+len(line) > maxBytes {
			break
		}
		sb.WriteString(line)
	}

	var findings []HardwareFinding
	for _, f := range p.Findings {
		switch f.Status {
		case HardwareStatusVerified:
			findings = append(findings, f)
		case HardwareStatusStale:
			staleCount++
		}
	}
	sort.Slice(findings, func(i, j int) bool {
		if findings[i].Category != findings[j].Category {
			return findings[i].Category < findings[j].Category
		}
		return findings[i].ID < findings[j].ID
	})
	for _, f := range findings {
		line := fmt.Sprintf("- [%s] %s\n", f.Category, strings.Join(strings.Fields(f.Summary), " "))
		if sb.Len()+len(line) > maxBytes {
			break
		}
		sb.WriteString(line)
	}
	if staleCount > 0 {
		line := fmt.Sprintf("- stale_toolchain_entries: %d (re-run microbench/probe after toolchain change)\n", staleCount)
		if sb.Len()+len(line) <= maxBytes {
			sb.WriteString(line)
		}
	}
	out := strings.TrimSpace(sb.String())
	if len(out) <= maxBytes {
		return out
	}
	n := maxBytes
	for n > 0 && !utf8.RuneStart(out[n]) {
		n--
	}
	return out[:n]
}
