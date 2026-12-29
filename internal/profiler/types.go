package profiler

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	BackendNCU        = "ncu"
	BackendNSys       = "nsys"
	BackendMcProfiler = "mcprofiler"
	BackendMcTracer   = "mctracer"
	BackendRocprofV3  = "rocprofv3"
	BackendCustom     = "custom"
)

// RunConfig configures live capture or offline zero-GPU parsing for official profilers.
type RunConfig struct {
	Ctx            context.Context // cancels a live capture (default: background)
	Env            []string        // extra environment of the profiled command
	Backend        string
	ProfilerBin    string
	WorkDir        string
	ParseFile      string
	StageTracePath string
	ArchSpecPath   string
	ArchSpec       *verify.ArchSpec
	Command        []string
	CustomCmd      []string
	ConfigPath     string
	Metrics        string
	KernelName     string
	LaunchSkip     int
	LaunchCount    int
	CaptureRange   bool
	TimeoutSec     int
	HostGuard      *adapter.HostGuardConfig
	MemoryStore    *memory.Store
	EpisodeID      string
	Family         string
	Cases          []string
	Verifier       *verify.Client
	searchRoots    []string
}

type kernelTraceHint struct {
	opName     string
	kernelFile string
	callStack  []string
}

// RawProfile is the backend-agnostic parsed output before Rust physical diagnosis.
type RawProfile struct {
	Backend           string                      `json:"backend"`
	Kernels           []verify.ProfileKernelInput `json:"kernels"`
	MissingDimensions []string                    `json:"collector_missing_dimensions,omitempty"`
	Warnings          []string                    `json:"collector_warnings,omitempty"`
	RawBytes          []byte                      `json:"-"`
	traceHints        []kernelTraceHint
}

func LoadArchSpec(path string) (*verify.ArchSpec, error) {
	if strings.TrimSpace(path) == "" {
		return nil, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read arch spec %q: %w", path, err)
	}
	var wrapped struct {
		ArchSpec *verify.ArchSpec `json:"arch_spec"`
	}
	if err := json.Unmarshal(b, &wrapped); err == nil && wrapped.ArchSpec != nil && strings.TrimSpace(wrapped.ArchSpec.Name) != "" {
		return wrapped.ArchSpec, nil
	}
	var spec verify.ArchSpec
	if err := json.Unmarshal(b, &spec); err != nil {
		return nil, fmt.Errorf("parse arch spec %q: %w", path, err)
	}
	return &spec, nil
}

func parseCleanFloat(raw string) (float64, bool) {
	s := strings.TrimSpace(raw)
	s = strings.TrimSuffix(s, "%")
	s = strings.ReplaceAll(s, ",", "")
	if s == "" || s == "-" || strings.EqualFold(s, "n/a") || strings.EqualFold(s, "na") {
		return 0, false
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

var thousandsNumberRe = regexp.MustCompile(`^\d{1,3}(,\d{3})+(\.\d+)?$`)

func parseTupleProduct(raw string) (uint64, bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return 0, false
	}
	wrapped := (strings.HasPrefix(trimmed, "(") && strings.HasSuffix(trimmed, ")")) ||
		(strings.HasPrefix(trimmed, "[") && strings.HasSuffix(trimmed, "]")) ||
		(strings.HasPrefix(trimmed, "{") && strings.HasSuffix(trimmed, "}"))
	if !wrapped && thousandsNumberRe.MatchString(trimmed) {
		f, ok := parseCleanFloat(trimmed)
		if !ok || f <= 0 {
			return 0, false
		}
		return uint64(f + 0.5), true
	}
	s := strings.Trim(trimmed, "()[]{}")
	if s == "" {
		return 0, false
	}
	if !strings.Contains(s, ",") {
		f, ok := parseCleanFloat(s)
		if !ok || f <= 0 {
			return 0, false
		}
		return uint64(f + 0.5), true
	}
	prod := uint64(1)
	count := 0
	for _, part := range strings.Split(s, ",") {
		f, ok := parseCleanFloat(part)
		if !ok || f <= 0 {
			return 0, false
		}
		prod *= uint64(f + 0.5)
		count++
	}
	if count == 0 {
		return 0, false
	}
	return prod, true
}

func convertToMicros(val float64, unit string) (float64, bool) {
	u := strings.ToLower(strings.TrimSpace(unit))
	switch u {
	case "ns", "nsecond", "nsec", "nanosecond", "nanoseconds":
		return val / 1000.0, true
	case "us", "usecond", "usec", "microsecond", "microseconds":
		return val, true
	case "ms", "msecond", "msec", "millisecond", "milliseconds":
		return val * 1000.0, true
	case "s", "second", "sec", "seconds":
		return val * 1_000_000.0, true
	default:
		return 0, false
	}
}

func convertToBytes(val float64, unit string) (float64, bool) {
	u := strings.ToLower(strings.TrimSpace(unit))
	switch u {
	case "b", "byte", "bytes", "b/block", "byte/block", "bytes/block":
		return val, true
	case "kb", "kbyte", "kbytes", "kib", "kbyte/block", "kbytes/block":
		return val * 1024.0, true
	case "mb", "mbyte", "mbytes", "mib", "mbyte/block", "mbytes/block":
		return val * 1024.0 * 1024.0, true
	case "gb", "gbyte", "gbytes", "gib":
		return val * 1024.0 * 1024.0 * 1024.0, true
	default:
		return 0, false
	}
}

func floatPtr(v float64) *float64 { return &v }
func uintPtr(v uint64) *uint64    { return &v }

func dedupStrings(in []string) []string {
	seen := make(map[string]struct{}, len(in))
	var out []string
	for _, s := range in {
		if s == "" {
			continue
		}
		if _, ok := seen[s]; ok {
			continue
		}
		seen[s] = struct{}{}
		out = append(out, s)
	}
	return out
}
