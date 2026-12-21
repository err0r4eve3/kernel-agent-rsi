package adapter

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// CmdAdapterSpec configures a pure-Go, process-isolated external GPU adapter
// (e.g. nvcc/CUDA, ROCm/HIP, Triton CLI) where compile, reference generation,
// correctness checking, and timing each run in separate OS process groups.
type CmdAdapterSpec struct {
	CompileCmd   []string `json:"compile_cmd,omitempty"`
	ReferenceCmd []string `json:"reference_cmd,omitempty"`
	CheckCmd     []string `json:"check_cmd,omitempty"`
	BenchCmd     []string `json:"bench_cmd"`
	FlushCmd     []string `json:"flush_cmd,omitempty"`
	TimeoutSec   int      `json:"timeout_sec,omitempty"`
	IsolateEnv   []string `json:"isolate_env,omitempty"`
}

func expandArgs(tmpl []string, vars map[string]string) []string {
	out := make([]string, len(tmpl))
	for i, part := range tmpl {
		s := part
		for k, v := range vars {
			s = strings.ReplaceAll(s, "{"+k+"}", v)
		}
		out[i] = s
	}
	return out
}

func parseSamplesOutput(raw []byte) ([]float64, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" {
		return nil, fmt.Errorf("bench command produced empty stdout")
	}
	// Accept JSON object {"samples_us": [...]}, JSON array [...], or whitespace-separated floats.
	if strings.HasPrefix(trimmed, "{") {
		var obj struct {
			SamplesUs []float64 `json:"samples_us"`
		}
		if err := json.Unmarshal([]byte(trimmed), &obj); err != nil {
			return nil, fmt.Errorf("parse bench JSON object: %w", err)
		}
		if len(obj.SamplesUs) == 0 {
			return nil, fmt.Errorf("bench JSON object missing samples_us")
		}
		return obj.SamplesUs, nil
	}
	if strings.HasPrefix(trimmed, "[") {
		var arr []float64
		if err := json.Unmarshal([]byte(trimmed), &arr); err != nil {
			return nil, fmt.Errorf("parse bench JSON array: %w", err)
		}
		if len(arr) == 0 {
			return nil, fmt.Errorf("bench JSON array is empty")
		}
		return arr, nil
	}
	var vals []float64
	for _, tok := range strings.Fields(trimmed) {
		v, err := strconv.ParseFloat(tok, 64)
		if err != nil {
			return nil, fmt.Errorf("parse bench float %q: %w", tok, err)
		}
		vals = append(vals, v)
	}
	if len(vals) == 0 {
		return nil, fmt.Errorf("no timing samples parsed from bench stdout")
	}
	return vals, nil
}

// RunCmdAdapterCLI executes a process-isolated external GPU adapter defined by CmdAdapterSpec.
func RunCmdAdapterCLI(args []string, stdout io.Writer) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: adapter-cmd --spec <file> <preflight|measure> [flags]")
	}
	// Allow `--spec` either before or after the action subcommand.
	var specPath string
	var rest []string
	for i := 0; i < len(args); i++ {
		if args[i] == "--spec" && i+1 < len(args) {
			specPath = args[i+1]
			i++
			continue
		}
		if strings.HasPrefix(args[i], "--spec=") {
			specPath = strings.TrimPrefix(args[i], "--spec=")
			continue
		}
		rest = append(rest, args[i])
	}
	if len(rest) < 1 {
		return fmt.Errorf("missing action (preflight|measure)")
	}
	action := rest[0]
	if action != "preflight" && action != "measure" {
		return fmt.Errorf("unknown adapter-cmd action %q", action)
	}

	fs := flag.NewFlagSet("adapter-cmd "+action, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	source := fs.String("source", "", "source file path")
	caseID := fs.Int("case", 0, "case ID")
	mode := fs.String("mode", "public", "mode")
	seed := fs.Int("seed", 20260101, "seed")
	cacheDir := fs.String("cache-dir", "", "compilation cache dir")
	samples := fs.Int("samples", 10, "sample count")
	timingMode := fs.String("timing-mode", "cold", "cold|warm")
	flushBytes := fs.Int64("flush-bytes", 256<<20, "L2 flush bytes")
	monitorName := fs.String("monitor", "noop", "GPU monitor backend")
	deviceIndex := fs.Int("device-index", 0, "GPU device index")
	if err := fs.Parse(rest[1:]); err != nil {
		return err
	}
	if specPath == "" || *source == "" {
		return fmt.Errorf("--spec and --source are required")
	}

	specBytes, err := os.ReadFile(specPath)
	if err != nil {
		return err
	}
	var spec CmdAdapterSpec
	if err := json.Unmarshal(specBytes, &spec); err != nil {
		return fmt.Errorf("parse adapter spec: %w", err)
	}
	if len(spec.BenchCmd) == 0 {
		return fmt.Errorf("adapter spec bench_cmd must be nonempty")
	}

	absSource, err := filepath.Abs(*source)
	if err != nil {
		return err
	}
	srcSHA, err := SHA256File(absSource)
	if err != nil {
		return err
	}

	workCache := *cacheDir
	if workCache == "" {
		short := srcSHA
		if len(short) > 16 {
			short = short[:16]
		}
		tmp, err := os.MkdirTemp("", "karsi-cmd-cache-"+short+"-*")
		if err != nil {
			return err
		}
		workCache = tmp
	} else {
		if err := os.MkdirAll(workCache, 0o755); err != nil {
			return err
		}
		workCache, _ = filepath.Abs(workCache)
	}

	refDir, err := os.MkdirTemp("", "karsi-ref-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(refDir)

	artifact := filepath.Join(workCache, fmt.Sprintf("kernel_case_%d", *caseID))
	refOut := filepath.Join(refDir, fmt.Sprintf("ref_case_%d.bin", *caseID))

	timeout := time.Duration(spec.TimeoutSec) * time.Second
	if timeout <= 0 {
		timeout = DefaultAdapterTimeout
	}

	vars := map[string]string{
		"source":      absSource,
		"source_sha":  srcSHA,
		"case":        strconv.Itoa(*caseID),
		"mode":        *mode,
		"seed":        strconv.Itoa(*seed),
		"cache_dir":   workCache,
		"artifact":    artifact,
		"ref_out":     refOut,
		"samples":     strconv.Itoa(*samples),
		"timing_mode": *timingMode,
		"flush_bytes": strconv.FormatInt(*flushBytes, 10),
	}

	env := append([]string{"KARSI_CACHE_DIR=" + workCache}, spec.IsolateEnv...)

	// 1. Isolated compile step -> hash artifact as native_signature.
	var nativeSig *string
	if len(spec.CompileCmd) > 0 {
		cArgs := expandArgs(spec.CompileCmd, vars)
		cctx, ccancel := context.WithTimeout(context.Background(), timeout)
		_, cErr, err := runCmdWithProcessGroup(cctx, cArgs[0], cArgs[1:], env)
		ccancel()
		if err != nil {
			return fmt.Errorf("compile_cmd failed: %w (stderr=%s)", err, string(cErr))
		}
		if sig, serr := SHA256File(artifact); serr == nil {
			nativeSig = &sig
		} else {
			fallback := srcSHA + ":" + strconv.Itoa(*caseID)
			nativeSig = &fallback
		}
	} else {
		fallback := srcSHA + ":" + strconv.Itoa(*caseID)
		nativeSig = &fallback
	}

	// 2. Isolated reference generation (never shares process/memory with candidate).
	if len(spec.ReferenceCmd) > 0 {
		rArgs := expandArgs(spec.ReferenceCmd, vars)
		rctx, rcancel := context.WithTimeout(context.Background(), timeout)
		_, rErr, err := runCmdWithProcessGroup(rctx, rArgs[0], rArgs[1:], env)
		rcancel()
		if err != nil {
			return fmt.Errorf("reference_cmd failed: %w (stderr=%s)", err, string(rErr))
		}
	}

	// 3. Isolated correctness check in a separate subprocess.
	correct := true
	if len(spec.CheckCmd) > 0 {
		kArgs := expandArgs(spec.CheckCmd, vars)
		kctx, kcancel := context.WithTimeout(context.Background(), timeout)
		_, _, err := runCmdWithProcessGroup(kctx, kArgs[0], kArgs[1:], env)
		kcancel()
		correct = (err == nil)
	}

	if action == "preflight" {
		return json.NewEncoder(stdout).Encode(MeasureResult{
			SourceSHA256:    srcSHA,
			NativeSignature: nativeSig,
			Correct:         correct,
			CacheDir:        workCache,
		})
	}

	// 4. Isolated benchmark step with GPU utilization bracket.
	mon, err := GetMonitor(*monitorName, *deviceIndex)
	if err != nil {
		return err
	}
	envProto := MakeEnvironmentProtocol(*monitorName)
	RecordEnvironmentReading(envProto, mon, "before_percent")

	var samplesUs []float64
	flushes := 0
	if len(spec.FlushCmd) > 0 && *timingMode == "cold" {
		for i := 0; i < *samples; i++ {
			fArgs := expandArgs(spec.FlushCmd, vars)
			fctx, fcancel := context.WithTimeout(context.Background(), timeout)
			_, fErr, err := runCmdWithProcessGroup(fctx, fArgs[0], fArgs[1:], env)
			fcancel()
			if err != nil {
				return fmt.Errorf("flush_cmd failed: %w (stderr=%s)", err, string(fErr))
			}
			flushes++

			bVars := map[string]string{}
			for k, v := range vars {
				bVars[k] = v
			}
			bVars["samples"] = "1"
			bArgs := expandArgs(spec.BenchCmd, bVars)
			bctx, bcancel := context.WithTimeout(context.Background(), timeout)
			bOut, bErr, err := runCmdWithProcessGroup(bctx, bArgs[0], bArgs[1:], env)
			bcancel()
			if err != nil {
				return fmt.Errorf("bench_cmd failed: %w (stderr=%s)", err, string(bErr))
			}
			vals, perr := parseSamplesOutput(bOut)
			if perr != nil {
				return perr
			}
			samplesUs = append(samplesUs, vals[0])
		}
	} else {
		bArgs := expandArgs(spec.BenchCmd, vars)
		bctx, bcancel := context.WithTimeout(context.Background(), timeout)
		bOut, bErr, err := runCmdWithProcessGroup(bctx, bArgs[0], bArgs[1:], env)
		bcancel()
		if err != nil {
			return fmt.Errorf("bench_cmd failed: %w (stderr=%s)", err, string(bErr))
		}
		vals, perr := parseSamplesOutput(bOut)
		if perr != nil {
			return perr
		}
		samplesUs = vals
		if *timingMode == "cold" {
			flushes = len(samplesUs)
		}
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

	return json.NewEncoder(stdout).Encode(MeasureResult{
		SourceSHA256:        srcSHA,
		NativeSignature:     nativeSig,
		Correct:             correct,
		SamplesUs:           samplesUs,
		MedianUs:            medianFloat64(samplesUs),
		ColdProtocol:        coldProto,
		EnvironmentProtocol: envProto,
		CacheDir:            workCache,
	})
}
