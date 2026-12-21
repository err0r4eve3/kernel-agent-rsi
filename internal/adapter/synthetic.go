package adapter

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"time"
)

type syntheticSpec struct {
	LatencyUs float64 `json:"latency_us"`
	JitterPct float64 `json:"jitter_pct"`
	Correct   *bool   `json:"correct"`
}

func medianFloat64(values []float64) *float64 {
	if len(values) == 0 {
		return nil
	}
	cp := append([]float64(nil), values...)
	sort.Float64s(cp)
	n := len(cp)
	var m float64
	if n%2 == 1 {
		m = cp[n/2]
	} else {
		m = 0.5 * (cp[n/2-1] + cp[n/2])
	}
	return &m
}

// RunSyntheticCLI implements the pure-Go synthetic adapter CLI (`preflight` | `measure`).
func RunSyntheticCLI(args []string, stdout io.Writer) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: adapter-synthetic <preflight|measure> [flags]")
	}
	action := args[0]
	if action != "preflight" && action != "measure" {
		return fmt.Errorf("unknown adapter-synthetic action %q", action)
	}

	fs := flag.NewFlagSet("adapter-synthetic "+action, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	source := fs.String("source", "", "source JSON file")
	caseID := fs.Int("case", 0, "case ID")
	_ = fs.String("mode", "public", "mode")
	_ = fs.Int("seed", 20260101, "seed")
	cacheDir := fs.String("cache-dir", "", "optional cache dir")
	samples := fs.Int("samples", 10, "sample count")
	timingMode := fs.String("timing-mode", "cold", "cold|warm")
	flushBytes := fs.Int64("flush-bytes", 256<<20, "L2 flush bytes")
	monitorName := fs.String("monitor", "noop", "GPU monitor backend")
	deviceIndex := fs.Int("device-index", 0, "GPU device index")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if *source == "" {
		return fmt.Errorf("--source is required")
	}

	absSource, err := filepath.Abs(*source)
	if err != nil {
		return err
	}
	raw, err := os.ReadFile(absSource)
	if err != nil {
		return err
	}
	srcSum := sha256.Sum256(raw)
	srcSHA := hex.EncodeToString(srcSum[:])

	sigSum := sha256.Sum256([]byte(string(raw) + fmt.Sprintf(":case=%d", *caseID)))
	nativeSig := hex.EncodeToString(sigSum[:])

	if *cacheDir != "" {
		if err := os.MkdirAll(*cacheDir, 0o755); err != nil {
			return err
		}
	}

	var spec syntheticSpec
	if err := json.Unmarshal(raw, &spec); err != nil {
		return fmt.Errorf("parse synthetic source %s: %w", absSource, err)
	}
	if spec.JitterPct <= 0 {
		spec.JitterPct = 0.3
	}
	correct := true
	if spec.Correct != nil {
		correct = *spec.Correct
	}

	if action == "preflight" {
		return json.NewEncoder(stdout).Encode(MeasureResult{
			SourceSHA256:    srcSHA,
			NativeSignature: &nativeSig,
			Correct:         correct,
			CacheDir:        *cacheDir,
		})
	}

	mon, err := GetMonitor(*monitorName, *deviceIndex)
	if err != nil {
		return err
	}
	envProto := MakeEnvironmentProtocol(*monitorName)
	RecordEnvironmentReading(envProto, mon, "before_percent")

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	samplesUs := make([]float64, 0, *samples)
	flushes := 0
	for i := 0; i < *samples; i++ {
		if *timingMode == "cold" {
			flushes++
		}
		jitter := (rng.Float64()*2.0 - 1.0) * spec.JitterPct / 100.0
		samplesUs = append(samplesUs, spec.LatencyUs*(1.0+jitter))
	}

	RecordEnvironmentReading(envProto, mon, "after_percent")

	var coldProto map[string]any
	if *timingMode == "cold" {
		coldProto = map[string]any{
			"schema":           ColdSchema,
			"flush_bytes":      *flushBytes,
			"samples":          len(samplesUs),
			"pre_call_flushes": flushes,
			"aggregation":      "median",
		}
	}

	absCache := ""
	if *cacheDir != "" {
		if c, err := filepath.Abs(*cacheDir); err == nil {
			absCache = c
		} else {
			absCache = *cacheDir
		}
	}

	return json.NewEncoder(stdout).Encode(MeasureResult{
		SourceSHA256:        srcSHA,
		NativeSignature:     &nativeSig,
		Correct:             correct,
		SamplesUs:           samplesUs,
		MedianUs:            medianFloat64(samplesUs),
		ColdProtocol:        coldProto,
		EnvironmentProtocol: envProto,
		CacheDir:            absCache,
	})
}
