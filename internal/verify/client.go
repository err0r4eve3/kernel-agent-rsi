package verify

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	IPCSchema          = "karsi-ipc/v1"
	DefaultCallTimeout = 30 * time.Second
	maxStderrBytes     = 256 * 1024
)

type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	origLen := len(p)
	if len(p) >= maxStderrBytes {
		b.buf.Reset()
		_, _ = b.buf.Write(p[len(p)-maxStderrBytes:])
		return origLen, nil
	}
	if b.buf.Len()+len(p) > maxStderrBytes {
		keep := maxStderrBytes - len(p)
		tail := append([]byte(nil), b.buf.Bytes()[b.buf.Len()-keep:]...)
		b.buf.Reset()
		_, _ = b.buf.Write(tail)
	}
	_, _ = b.buf.Write(p)
	return origLen, nil
}

func (b *syncBuffer) Reset() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.buf.Reset()
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// Client talks to the Rust `karsi-verify` binary over versioned JSON-lines IPC.
// No CGO is used; the subprocess is kept warm in its own process group, killed
// cleanly on timeout, and restarted on EOF/crash.
type Client struct {
	binPath string
	// test seam: a test does not wait for the real limit
	CallTimeout time.Duration
	mu          sync.Mutex
	cmd         *exec.Cmd
	stdin       io.WriteCloser
	stdout      *bufio.Reader
	stderr      syncBuffer
	nextID      atomic.Uint64
}

// DiscoverBinary locates `karsi-verify` from env, repo target/bin paths (relative to cwd
// or the running executable), or PATH.
func DiscoverBinary(explicit string) (string, error) {
	cwd, _ := os.Getwd()
	exePath, _ := os.Executable()
	return discoverBinaryFrom(explicit, cwd, exePath)
}

func walkFindVerify(startDir string, includeSibling bool) string {
	if startDir == "" {
		return ""
	}
	dir := startDir
	first := true
	for {
		rels := []string{
			filepath.Join("target", "release", "karsi-verify"),
			filepath.Join("target", "debug", "karsi-verify"),
			filepath.Join("bin", "karsi-verify"),
		}
		if first && includeSibling {
			rels = append([]string{"karsi-verify"}, rels...)
		}
		for _, rel := range rels {
			cand := filepath.Join(dir, rel)
			if info, err := os.Stat(cand); err == nil && !info.IsDir() {
				return cand
			}
		}
		first = false
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	return ""
}

func discoverBinaryFrom(explicit, cwd, exePath string) (string, error) {
	if explicit != "" {
		if info, err := os.Stat(explicit); err == nil && !info.IsDir() {
			return explicit, nil
		}
		return "", fmt.Errorf("karsi-verify binary not found at %q", explicit)
	}
	if env := os.Getenv("KARSI_VERIFY_BIN"); env != "" {
		if info, err := os.Stat(env); err == nil && !info.IsDir() {
			return env, nil
		}
		return "", fmt.Errorf("KARSI_VERIFY_BIN not found at %q", env)
	}
	if found := walkFindVerify(cwd, false); found != "" {
		return found, nil
	}
	if exePath != "" {
		resolved := exePath
		if r, err := filepath.EvalSymlinks(exePath); err == nil {
			resolved = r
		}
		if found := walkFindVerify(filepath.Dir(resolved), true); found != "" {
			return found, nil
		}
	}
	if p, err := exec.LookPath("karsi-verify"); err == nil {
		return p, nil
	}
	return "", errors.New("karsi-verify binary not found (build with `cargo build --bin karsi-verify` or set KARSI_VERIFY_BIN)")
}

// NewClient constructs a lazy IPC client bound to the given binary (or auto-discovered).
func NewClient(binPath string) (*Client, error) {
	resolved, err := DiscoverBinary(binPath)
	if err != nil {
		return nil, err
	}
	return &Client{binPath: resolved}, nil
}

func (c *Client) ensureLocked() error {
	if c.cmd != nil && c.stdin != nil && c.stdout != nil {
		return nil
	}
	c.stderr.Reset()
	cmd := exec.Command(c.binPath, "ipc")
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Stderr = &c.stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return err
	}
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		_ = stdout.Close()
		return err
	}
	c.cmd = cmd
	c.stdin = stdin
	c.stdout = bufio.NewReaderSize(stdout, 1<<20)
	return nil
}

func (c *Client) killLocked() {
	if c.stdin != nil {
		_ = c.stdin.Close()
		c.stdin = nil
	}
	if c.cmd != nil && c.cmd.Process != nil {
		// Kill entire process group so wedged children never deadlock Wait().
		_ = syscall.Kill(-c.cmd.Process.Pid, syscall.SIGKILL)
		_ = c.cmd.Process.Kill()
	}
}

func (c *Client) waitLocked() {
	if c.cmd != nil {
		_ = c.cmd.Wait()
		c.cmd = nil
	}
	c.stdout = nil
}

func (c *Client) resetLocked() {
	c.killLocked()
	c.waitLocked()
}

// Close terminates the underlying IPC worker process if running.
func (c *Client) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.resetLocked()
	return nil
}

type ipcRequest struct {
	Schema  string `json:"schema"`
	ID      uint64 `json:"id"`
	Op      string `json:"op"`
	Payload any    `json:"payload"`
}

type ipcResponse struct {
	Schema string          `json:"schema"`
	ID     uint64          `json:"id"`
	OK     bool            `json:"ok"`
	Result json.RawMessage `json:"result,omitempty"`
	Error  string          `json:"error,omitempty"`
}

// Call sends a single JSON-lines request to `karsi-verify ipc` using CallTimeout.
func (c *Client) Call(op string, payload any, out any) error {
	timeout := c.CallTimeout
	if timeout <= 0 {
		timeout = DefaultCallTimeout
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	return c.CallContext(ctx, op, payload, out)
}

// CallContext sends a single JSON-lines request to `karsi-verify ipc` honoring ctx cancellation/timeout.
func (c *Client) CallContext(ctx context.Context, op string, payload any, out any) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if payload == nil {
		payload = map[string]any{}
	}
	req := ipcRequest{
		Schema:  IPCSchema,
		ID:      c.nextID.Add(1),
		Op:      op,
		Payload: payload,
	}
	line, err := json.Marshal(req)
	if err != nil {
		return err
	}
	line = append(line, '\n')

	var respLine []byte
	for attempt := 0; attempt < 2; attempt++ {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("karsi-verify %s aborted: %w", op, err)
		}
		if err := c.ensureLocked(); err != nil {
			return err
		}
		writeCh := make(chan error, 1)
		writer := c.stdin
		go func() {
			_, werr := writer.Write(line)
			writeCh <- werr
		}()
		select {
		case werr := <-writeCh:
			if werr != nil {
				c.resetLocked()
				if attempt == 1 {
					return fmt.Errorf("karsi-verify write failed for %s: %w", op, werr)
				}
				continue
			}
		case <-ctx.Done():
			c.killLocked()
			<-writeCh
			c.waitLocked()
			return fmt.Errorf("karsi-verify %s timed out/canceled while writing: %w", op, ctx.Err())
		}

		reader := c.stdout
		type readResult struct {
			data []byte
			err  error
		}
		ch := make(chan readResult, 1)
		go func() {
			data, rerr := reader.ReadBytes('\n')
			ch <- readResult{data: data, err: rerr}
		}()

		select {
		case r := <-ch:
			if r.err != nil {
				c.resetLocked()
				stderr := c.stderr.String()
				if attempt == 1 {
					return fmt.Errorf("karsi-verify read failed for %s: %w (stderr=%s)", op, r.err, stderr)
				}
				continue
			}
			respLine = r.data
		case <-ctx.Done():
			// Kill process group and wait for pipe reader to finish BEFORE calling cmd.Wait().
			c.killLocked()
			<-ch
			c.waitLocked()
			return fmt.Errorf("karsi-verify %s timed out/canceled: %w", op, ctx.Err())
		}
		break
	}

	var resp ipcResponse
	if err := json.Unmarshal(respLine, &resp); err != nil {
		return fmt.Errorf("karsi-verify invalid response for %s: %w", op, err)
	}
	if resp.ID != req.ID {
		c.resetLocked()
		return fmt.Errorf("karsi-verify response ID mismatch for %s: got %d want %d", op, resp.ID, req.ID)
	}
	if !resp.OK {
		return fmt.Errorf("karsi-verify %s error: %s", op, resp.Error)
	}
	if out != nil && len(resp.Result) > 0 {
		if err := json.Unmarshal(resp.Result, out); err != nil {
			return fmt.Errorf("karsi-verify decode %s result: %w", op, err)
		}
	}
	return nil
}

// --- Shared typed payloads ---

type LintDiagnostic struct {
	RuleID   string `json:"rule_id"`
	Severity string `json:"severity"`
	Line     int    `json:"line"`
	Message  string `json:"message"`
	Excerpt  string `json:"excerpt"`
}

type LintReport struct {
	Domain       string           `json:"domain"`
	Passed       bool             `json:"passed"`
	ErrorCount   int              `json:"error_count"`
	WarningCount int              `json:"warning_count"`
	Diagnostics  []LintDiagnostic `json:"diagnostics"`
}

type PreflightPolicy struct {
	BannedImports         []string `json:"banned_imports,omitempty"`
	BannedAttrs           []string `json:"banned_attrs,omitempty"`
	BannedPrivateAttrs    *bool    `json:"banned_private_attrs,omitempty"`
	BannedDottedAttrs     []string `json:"banned_dotted_attrs,omitempty"`
	ForbidClasses         bool     `json:"forbid_classes,omitempty"`
	BannedCalls           []string `json:"banned_calls,omitempty"`
	BannedSubstrings      []string `json:"banned_substrings,omitempty"`
	AllowPrivateAttrNames []string `json:"allow_private_attr_names,omitempty"`
	AllowDynamicTokens    []string `json:"allow_dynamic_tokens,omitempty"`
	AllowCUDATokens       []string `json:"allow_cuda_tokens,omitempty"`
	Language              string   `json:"language,omitempty"`
	TargetWarpSize        *uint64  `json:"target_warp_size,omitempty"`
	TargetBackend         string   `json:"target_backend,omitempty"`
	StrictFP32            bool     `json:"strict_fp32,omitempty"`
	MaxThreadsPerBlock    *uint64  `json:"max_threads_per_block,omitempty"`
	StrictPortability     bool     `json:"strict_portability,omitempty"`
	// HarnessBoundary toggles KP15 (default on when nil).
	HarnessBoundary *bool `json:"harness_boundary,omitempty"`
	// AllowNativeCPPExtension opts Python benchmarks into audited load_inline C++/CUDA/HIP/MACA extensions.
	AllowNativeCPPExtension bool `json:"allow_native_cpp_extension,omitempty"`
	// OperatorDefinitionJSON carries an optional FlashInfer definition.json for strict T0 symbolic checks.
	OperatorDefinitionJSON string `json:"operator_definition_json,omitempty"`
	// OperatorReferencePy carries an optional Atrex reference.py for strict T0 symbolic checks.
	OperatorReferencePy string `json:"operator_reference_py,omitempty"`
	// DestinationPassingStyle marks run(inputs..., outputs...) signatures for FlashInfer T0 symbolic checks.
	DestinationPassingStyle bool `json:"destination_passing_style,omitempty"`
	// DataDependentShapes marks an operator whose output sizes depend on input values (torch.nonzero).
	// Its candidates must read a size on the host, so KP39 only warns about that read.
	DataDependentShapes bool `json:"data_dependent_shapes,omitempty"`
}

type MemoryLintConfig struct {
	KnownEpisodeIDs    []string `json:"known_episode_ids,omitempty"`
	EndpointAllowlist  []string `json:"endpoint_allowlist,omitempty"`
	IsL0Index          bool     `json:"is_l0_index,omitempty"`
	L0MaxLines         int      `json:"l0_max_lines,omitempty"`
	L0MaxBytes         int      `json:"l0_max_bytes,omitempty"`
	ExistingNoteFiles  []string `json:"existing_note_files,omitempty"`
	StrictSources      bool     `json:"strict_sources,omitempty"`
	CheckKnownEpisodes bool     `json:"check_known_episodes,omitempty"`
}

type KbLintConfig struct {
	MaxBytes            *int  `json:"max_bytes,omitempty"`
	RequireBoundary     *bool `json:"require_boundary,omitempty"`
	StrictDistilledArch *bool `json:"strict_distilled_arch,omitempty"`
}

type RetroLintConfig struct {
	RequireStrictLayers bool `json:"require_strict_layers,omitempty"`
}

type VerdictOptions struct {
	FloorPct                float64 `json:"floor_pct,omitempty"`
	SigmaMult               float64 `json:"sigma_mult,omitempty"`
	MinPairs                int     `json:"min_pairs,omitempty"`
	ExpectedFlushBytes      *int64  `json:"expected_flush_bytes,omitempty"`
	AllowIdenticalCases     []any   `json:"allow_identical_cases,omitempty"`
	FWERComparisons         int     `json:"fwer_comparisons,omitempty"`
	AnomalySpeedupThreshold float64 `json:"anomaly_speedup_threshold,omitempty"`
}

// OrRecorded fills each option that o leaves unset from the options that first judged the rows. Without them a
// second judgment would call a permitted identical case a failure and would drop the multi-case correction.
func (o VerdictOptions) OrRecorded(rec VerdictOptions) VerdictOptions {
	o.FloorPct = cmp.Or(o.FloorPct, rec.FloorPct)
	o.SigmaMult = cmp.Or(o.SigmaMult, rec.SigmaMult)
	o.MinPairs = cmp.Or(o.MinPairs, rec.MinPairs)
	o.ExpectedFlushBytes = cmp.Or(o.ExpectedFlushBytes, rec.ExpectedFlushBytes)
	if o.AllowIdenticalCases == nil {
		o.AllowIdenticalCases = rec.AllowIdenticalCases
	}
	o.FWERComparisons = cmp.Or(o.FWERComparisons, rec.FWERComparisons)
	o.AnomalySpeedupThreshold = cmp.Or(o.AnomalySpeedupThreshold, rec.AnomalySpeedupThreshold)
	return o
}

type VerdictResult struct {
	Case                any       `json:"case"`
	Verdict             string    `json:"verdict"`
	MeanReductionPct    *float64  `json:"mean_reduction_pct"`
	MarginPct           *float64  `json:"margin_pct"`
	NPairs              int       `json:"n_pairs"`
	ControlUs           *float64  `json:"control_us"`
	CandidateUs         *float64  `json:"candidate_us"`
	Reasons             []string  `json:"reasons"`
	PairReductionsPct   []float64 `json:"pair_reductions_pct"`
	AnomalySpeedupAudit bool      `json:"anomaly_speedup_audit,omitempty"`
}

type VerdictResponse struct {
	Verdicts []VerdictResult `json:"verdicts"`
	ExitCode int             `json:"exit_code"`
	Markdown string          `json:"markdown,omitempty"`
}

type VerdictTransition struct {
	Key string `json:"key"`
	Old string `json:"old"`
	New string `json:"new"`
}

type RegradeReport struct {
	WasPassNowFail     []VerdictTransition `json:"was_pass_now_fail"`
	WasFailNowPass     []VerdictTransition `json:"was_fail_now_pass"`
	Unchanged          []string            `json:"unchanged"`
	OnlyInOld          []string            `json:"only_in_old"`
	OnlyInNew          []string            `json:"only_in_new"`
	RelaxationDetected bool                `json:"relaxation_detected"`
}

type EarlyStopResult struct {
	Stopped bool `json:"stopped"`
	StopAt  *int `json:"stop_at"`
}

type ByteFloorResult struct {
	Status       string  `json:"status"`
	MeasuredUs   float64 `json:"measured_us"`
	TransferUs   float64 `json:"transfer_us"`
	LaunchFloor  float64 `json:"launch_floor_us"`
	FloorUs      float64 `json:"floor_us"`
	ThresholdUs  float64 `json:"threshold_us"`
	RatioToFloor float64 `json:"ratio_to_floor"`
	Suspicious   bool    `json:"suspicious"`
}

type RooflineResult struct {
	MeasuredUs          float64 `json:"measured_us"`
	ArithmeticIntensity float64 `json:"arithmetic_intensity"`
	ComputeUs           float64 `json:"compute_us"`
	MemoryUs            float64 `json:"memory_us"`
	IdealUs             float64 `json:"ideal_us"`
	RooflinePct         float64 `json:"roofline_pct"`
	Bound               string  `json:"bound"`
	Suspicious          bool    `json:"suspicious"`
}

// --- Typed RPC methods ---

func (c *Client) Selftest() (map[string]any, error) {
	var out map[string]any
	err := c.Call("selftest", map[string]any{}, &out)
	return out, err
}

func (c *Client) Verdict(rows any, opts VerdictOptions) (VerdictResponse, error) {
	var out VerdictResponse
	err := c.Call("verdict", map[string]any{"rows": rows, "options": opts}, &out)
	return out, err
}

func (c *Client) RegradeDiff(oldMap, newMap map[string]string) (RegradeReport, error) {
	var out RegradeReport
	err := c.Call("regrade_diff", map[string]any{"old": oldMap, "new": newMap}, &out)
	return out, err
}

func (c *Client) LintKernel(source string, policy *PreflightPolicy) (LintReport, error) {
	payload := map[string]any{"source": source}
	if policy != nil {
		payload["policy"] = policy
	}
	var out LintReport
	err := c.Call("lint_kernel", payload, &out)
	return out, err
}

func (c *Client) LintMemory(content string, cfg MemoryLintConfig) (LintReport, error) {
	var out LintReport
	err := c.Call("lint_memory", map[string]any{"content": content, "config": cfg}, &out)
	return out, err
}

func (c *Client) LintLedger(content string, maxDecisionLen, maxCorrectnessLen int) (LintReport, error) {
	if maxDecisionLen <= 0 {
		maxDecisionLen = 40
	}
	if maxCorrectnessLen <= 0 {
		maxCorrectnessLen = 64
	}
	var out LintReport
	err := c.Call("lint_ledger", map[string]any{
		"content":             content,
		"max_decision_len":    maxDecisionLen,
		"max_correctness_len": maxCorrectnessLen,
	}, &out)
	return out, err
}

func (c *Client) LintKB(content string, cfg KbLintConfig) (LintReport, error) {
	var out LintReport
	err := c.Call("lint_kb", map[string]any{"content": content, "config": cfg}, &out)
	return out, err
}

func (c *Client) LintRetro(content string, cfg RetroLintConfig) (LintReport, error) {
	var out LintReport
	err := c.Call("lint_retro", map[string]any{"content": content, "config": cfg}, &out)
	return out, err
}

func (c *Client) RedactSecrets(text string) (string, int, error) {
	var out struct {
		Text          string `json:"text"`
		RedactedCount int    `json:"redacted_count"`
	}
	err := c.Call("redact_secrets", map[string]any{"text": text}, &out)
	return out.Text, out.RedactedCount, err
}

func (c *Client) EarlyStop(lambda *float64, kMin int, delta float64, rule string, incumbentMean *float64, pairs [][2]*float64) (EarlyStopResult, error) {
	if rule == "" {
		rule = "t"
	}
	if kMin < 2 {
		kMin = 3
	}
	var out EarlyStopResult
	err := c.Call("early_stop", map[string]any{
		"lambda":         lambda,
		"k_min":          kMin,
		"delta":          delta,
		"rule":           rule,
		"incumbent_mean": incumbentMean,
		"pairs":          pairs,
	}, &out)
	return out, err
}

func (c *Client) ByteFloor(measuredUs float64, requiredBytes uint64, bandwidthGbps, launchUs, tolerance float64) (ByteFloorResult, error) {
	return c.ByteFloorDirectional(measuredUs, requiredBytes, nil, nil, bandwidthGbps, 0, 0, launchUs, tolerance)
}

func (c *Client) ByteFloorDirectional(measuredUs float64, requiredBytes uint64, readBytes, writeBytes *uint64, copyBwGbps, readBwGbps, writeBwGbps, launchUs, tolerance float64) (ByteFloorResult, error) {
	payload := map[string]any{
		"measured_us":         measuredUs,
		"required_bytes":      requiredBytes,
		"copy_bandwidth_gbps": copyBwGbps,
		"launch_floor_us":     launchUs,
		"tolerance":           tolerance,
	}
	addDirections(payload, readBytes, writeBytes, readBwGbps, writeBwGbps)
	var out ByteFloorResult
	err := c.Call("byte_floor", payload, &out)
	return out, err
}

// addDirections adds what is known about reads and writes apart.
func addDirections[T uint64 | float64](payload map[string]any, readBytes, writeBytes *T, readBwGbps, writeBwGbps float64) {
	if readBytes != nil {
		payload["read_bytes"] = *readBytes
	}
	if writeBytes != nil {
		payload["write_bytes"] = *writeBytes
	}
	if readBwGbps > 0 {
		payload["pure_read_bandwidth_gbps"] = readBwGbps
	}
	if writeBwGbps > 0 {
		payload["pure_write_bandwidth_gbps"] = writeBwGbps
	}
}

func (c *Client) Roofline(measuredUs, flops, bytesVal, peakGflops, bandwidthGbps, launchUs float64) (RooflineResult, error) {
	return c.RooflineDirectional(measuredUs, flops, bytesVal, nil, nil, peakGflops, bandwidthGbps, 0, 0, launchUs)
}

func (c *Client) RooflineDirectional(measuredUs, flops, bytesVal float64, readBytes, writeBytes *float64, peakGflops, copyBwGbps, readBwGbps, writeBwGbps, launchUs float64) (RooflineResult, error) {
	payload := map[string]any{
		"measured_us":    measuredUs,
		"flops":          flops,
		"bytes":          bytesVal,
		"peak_gflops":    peakGflops,
		"bandwidth_gbps": copyBwGbps,
		"launch_us":      launchUs,
	}
	addDirections(payload, readBytes, writeBytes, readBwGbps, writeBwGbps)
	var out RooflineResult
	err := c.Call("roofline", payload, &out)
	return out, err
}

func (c *Client) ZooAudit(expected []float64, variants any, config any) (map[string]any, error) {
	payload := map[string]any{
		"expected": expected,
		"variants": variants,
	}
	if config != nil {
		payload["config"] = config
	}
	var out map[string]any
	err := c.Call("zoo_audit", payload, &out)
	return out, err
}

type LeakHit struct {
	File    string `json:"file"`
	Line    int    `json:"line"`
	Rule    string `json:"rule"`
	Excerpt string `json:"excerpt"`
}

type LeakReport struct {
	Passed       bool      `json:"passed"`
	ScannedFiles int       `json:"scanned_files"`
	HitCount     int       `json:"hit_count"`
	Hits         []LeakHit `json:"hits"`
}

// --- Profiler IPC types (karsi-profile/v1) ---

type ArchSpec struct {
	Name                          string   `json:"name,omitempty"`
	NumCUs                        *uint64  `json:"num_cus,omitempty"`
	WarpSize                      *uint64  `json:"warp_size,omitempty"`
	MaxThreadsPerCU               *uint64  `json:"max_threads_per_cu,omitempty"`
	MaxThreadsPerBlock            *uint64  `json:"max_threads_per_block,omitempty"`
	MaxRegsPerCU                  *uint64  `json:"max_regs_per_cu,omitempty"`
	MaxSharedMemPerCUBytes        *uint64  `json:"max_shared_mem_per_cu_bytes,omitempty"`
	MaxSharedMemPerWorkgroupBytes *uint64  `json:"max_shared_mem_per_workgroup_bytes,omitempty"`
	L2CacheBytes                  *uint64  `json:"l2_cache_bytes,omitempty"`
	NumL2Partitions               *uint64  `json:"num_l2_partitions,omitempty"`
	RegAllocGranularity           *uint64  `json:"reg_alloc_granularity,omitempty"`
	MaxBlocksPerCU                *uint64  `json:"max_blocks_per_cu,omitempty"`
	PeakGFLOPS                    *float64 `json:"peak_gflops,omitempty"`
	CopyBandwidthGBPS             *float64 `json:"copy_bandwidth_gbps,omitempty"`
	PureReadBandwidthGBPS         *float64 `json:"pure_read_bandwidth_gbps,omitempty"`
	PureWriteBandwidthGBPS        *float64 `json:"pure_write_bandwidth_gbps,omitempty"`
	LaunchFloorUs                 *float64 `json:"launch_floor_us,omitempty"`
}

// PolicyWithArch returns a shallow copy of pol enriched with TargetBackend and TargetWarpSize from arch when unset.
func PolicyWithArch(pol *PreflightPolicy, arch *ArchSpec) *PreflightPolicy {
	if arch == nil {
		return pol
	}
	backend := InferBackendFromArch(arch.Name)
	if backend == "" && arch.WarpSize == nil {
		return pol
	}
	var cp PreflightPolicy
	if pol != nil {
		cp = *pol
	}
	if cp.TargetBackend == "" && backend != "" {
		cp.TargetBackend = backend
	}
	if cp.TargetWarpSize == nil && arch.WarpSize != nil && *arch.WarpSize > 0 {
		w := *arch.WarpSize
		cp.TargetWarpSize = &w
	}
	return &cp
}

type StallSample struct {
	Reason string  `json:"reason"`
	Pct    float64 `json:"pct"`
}

type ProfileKernelInput struct {
	Name               string             `json:"name"`
	DeviceTimeUs       *float64           `json:"device_time_us,omitempty"`
	Calls              *uint64            `json:"calls,omitempty"`
	GridCTAs           *uint64            `json:"grid_ctas,omitempty"`
	ThreadsPerBlock    *uint64            `json:"threads_per_block,omitempty"`
	RegistersPerThread *uint64            `json:"registers_per_thread,omitempty"`
	SharedMemBytes     *uint64            `json:"shared_mem_bytes,omitempty"`
	DRAMBytes          *float64           `json:"dram_bytes,omitempty"`
	FLOPs              *float64           `json:"flops,omitempty"`
	ComputePct         *float64           `json:"compute_pct,omitempty"`
	MemoryPct          *float64           `json:"memory_pct,omitempty"`
	L2HitPct           *float64           `json:"l2_hit_pct,omitempty"`
	WaveLifeCycles     *float64           `json:"wave_life_cycles,omitempty"`
	TotalCycles        *float64           `json:"total_cycles,omitempty"`
	StallTop           []StallSample      `json:"stall_top,omitempty"`
	RawMetrics         map[string]float64 `json:"raw_metrics,omitempty"`
	CanonicalName      string             `json:"canonical_name,omitempty"`
	Patchable          *bool              `json:"patchable,omitempty"`
	NonPatchableKind   string             `json:"non_patchable_kind,omitempty"`
	SourceFile         string             `json:"source_file,omitempty"`
	SourceLine         *int               `json:"source_line,omitempty"`
	ResolutionMethod   string             `json:"resolution_method,omitempty"`
}

type ProfileAnalyzeRequest struct {
	Backend                    string               `json:"backend"`
	Kernels                    []ProfileKernelInput `json:"kernels"`
	ArchSpec                   *ArchSpec            `json:"arch_spec,omitempty"`
	CollectorMissingDimensions []string             `json:"collector_missing_dimensions,omitempty"`
	CollectorWarnings          []string             `json:"collector_warnings,omitempty"`
}

type OccupancyAnalysis struct {
	ThreadLimitCTAs      *uint64  `json:"thread_limit_ctas"`
	RegisterLimitCTAs    *uint64  `json:"register_limit_ctas"`
	SharedMemLimitCTAs   *uint64  `json:"shared_mem_limit_ctas"`
	BlockLimitCTAs       *uint64  `json:"block_limit_ctas"`
	ResidentCTAsPerCU    *uint64  `json:"resident_ctas_per_cu"`
	ResidentThreadsPerCU *uint64  `json:"resident_threads_per_cu"`
	OccupancyPct         *float64 `json:"occupancy_pct"`
	LimitingFactor       string   `json:"limiting_factor"`
	Waves                *float64 `json:"waves"`
	SingleWave           *bool    `json:"single_wave"`
	IsUpperBound         bool     `json:"is_upper_bound"`
	Coverage             string   `json:"coverage"`
	MissingDimensions    []string `json:"missing_dimensions"`
}

type KernelDiagnosis struct {
	Name              string            `json:"name"`
	DeviceTimeUs      *float64          `json:"device_time_us"`
	Bottleneck        string            `json:"bottleneck"`
	Occupancy         OccupancyAnalysis `json:"occupancy"`
	ByteFloor         *ByteFloorResult  `json:"byte_floor"`
	Roofline          *RooflineResult   `json:"roofline"`
	RecommendedLevers []string          `json:"recommended_levers"`
	AntiPatterns      []string          `json:"anti_patterns"`
	Warnings          []string          `json:"warnings"`
	CanonicalName     string            `json:"canonical_name,omitempty"`
	Patchable         *bool             `json:"patchable,omitempty"`
	NonPatchableKind  string            `json:"non_patchable_kind,omitempty"`
	SourceFile        string            `json:"source_file,omitempty"`
	SourceLine        *int              `json:"source_line,omitempty"`
	ResolutionMethod  string            `json:"resolution_method,omitempty"`
}

type CoverageSummary struct {
	Overall                  string   `json:"overall"`
	MissingDimensions        []string `json:"missing_dimensions"`
	KernelsAnalyzed          int      `json:"kernels_analyzed"`
	KernelsWithFullOccupancy int      `json:"kernels_with_full_occupancy"`
}

type ProfileAnalysisReport struct {
	Schema    string            `json:"schema"`
	Backend   string            `json:"backend"`
	ArchName  *string           `json:"arch_name"`
	Coverage  CoverageSummary   `json:"coverage"`
	Warnings  []string          `json:"warnings"`
	Kernels   []KernelDiagnosis `json:"kernels"`
	EpisodeID string            `json:"episode_id,omitempty"`
}

func (c *Client) LeakCheck(path, patternsFile string, selftest bool) (LeakReport, error) {
	payload := map[string]any{
		"path":     path,
		"selftest": selftest,
	}
	if patternsFile != "" {
		payload["patterns_file"] = patternsFile
	}
	var out LeakReport
	err := c.Call("leak_check", payload, &out)
	return out, err
}

func (c *Client) AnalyzeProfile(req ProfileAnalyzeRequest) (ProfileAnalysisReport, error) {
	if req.Kernels == nil {
		req.Kernels = []ProfileKernelInput{}
	}
	var out ProfileAnalysisReport
	err := c.Call("analyze_profile", req, &out)
	return out, err
}

// --- Diagnostics & Routing IPC types (v0.5) ---

type PtxasKernelInfo struct {
	Name               string  `json:"name"`
	RegistersPerThread *uint64 `json:"registers_per_thread"`
	SmemBytes          uint64  `json:"smem_bytes"`
	LmemBytes          uint64  `json:"lmem_bytes"`
	SpillStoresBytes   uint64  `json:"spill_stores_bytes"`
	SpillLoadsBytes    uint64  `json:"spill_loads_bytes"`
	CmemBytes          uint64  `json:"cmem_bytes"`
	HasSpills          bool    `json:"has_spills"`
}

type PtxasReport struct {
	Kernels               []PtxasKernelInfo `json:"kernels"`
	HasSpills             bool              `json:"has_spills"`
	TotalSpillBytes       uint64            `json:"total_spill_bytes"`
	MaxRegistersPerThread *uint64           `json:"max_registers_per_thread"`
	Warnings              []string          `json:"warnings"`
}

type SanitizerReport struct {
	Passed           bool     `json:"passed"`
	ErrorCount       uint64   `json:"error_count"`
	HazardCategories []string `json:"hazard_categories"`
	Excerpts         []string `json:"excerpts"`
}

type AmdahlOpInput struct {
	Name             string   `json:"name"`
	DurationUs       float64  `json:"duration_us"`
	SpeedupCap       *float64 `json:"speedup_cap,omitempty"`
	LaunchFloorUs    *float64 `json:"launch_floor_us,omitempty"`
	Patchable        *bool    `json:"patchable,omitempty"`
	NonPatchableKind string   `json:"non_patchable_kind,omitempty"`
	SourceFile       string   `json:"source_file,omitempty"`
	SourceLine       *int     `json:"source_line,omitempty"`
	SourceSymbol     string   `json:"source_symbol,omitempty"`
	ResolutionMethod string   `json:"resolution_method,omitempty"`
}

type AmdahlOpRanked struct {
	Rank               int     `json:"rank"`
	Name               string  `json:"name"`
	DurationUs         float64 `json:"duration_us"`
	SharePct           float64 `json:"share_pct"`
	TheoreticalCeiling float64 `json:"theoretical_ceiling"`
	CappedCeiling      float64 `json:"capped_ceiling"`
	SpeedupCapUsed     float64 `json:"speedup_cap_used"`
	BelowLaunchFloor   bool    `json:"below_launch_floor"`
	Patchable          bool    `json:"patchable"`
	NonPatchableKind   string  `json:"non_patchable_kind,omitempty"`
	SourceFile         string  `json:"source_file,omitempty"`
	SourceLine         *int    `json:"source_line,omitempty"`
	SourceSymbol       string  `json:"source_symbol,omitempty"`
	ResolutionMethod   string  `json:"resolution_method,omitempty"`
}

type AmdahlRankReport struct {
	TotalDurationUs      float64          `json:"total_duration_us"`
	PatchableSharePct    float64          `json:"patchable_share_pct"`
	NonPatchableSharePct float64          `json:"non_patchable_share_pct"`
	Ranked               []AmdahlOpRanked `json:"ranked"`
}

func (c *Client) ParsePtxas(stderr string) (PtxasReport, error) {
	var out PtxasReport
	err := c.Call("parse_ptxas", map[string]any{"stderr": stderr}, &out)
	return out, err
}

func (c *Client) ParseSanitizer(output string) (SanitizerReport, error) {
	var out SanitizerReport
	err := c.Call("parse_sanitizer", map[string]any{"output": output}, &out)
	return out, err
}

func (c *Client) AmdahlRank(ops []AmdahlOpInput) (AmdahlRankReport, error) {
	var out AmdahlRankReport
	err := c.Call("amdahl_rank", map[string]any{"ops": ops}, &out)
	return out, err
}

// --- v0.6 Slow-LLM & FlashMLA types ---

type ShapeRouterReport struct {
	Sites                        [][]float64  `json:"sites"`
	Winners                      []int        `json:"winners"`
	Probes                       [][2]int     `json:"probes"`
	Fallback                     int          `json:"fallback"`
	Bounds                       [][2]float64 `json:"bounds"`
	Scores                       [][]float64  `json:"scores"`
	SelectedArms                 []int        `json:"selected_arms"`
	PortfolioLatencyUs           float64      `json:"portfolio_latency_us"`
	BestSingleLatencyUs          float64      `json:"best_single_latency_us"`
	BaselineLatencyUs            float64      `json:"baseline_latency_us"`
	PortfolioSpeedupVsBaseline   float64      `json:"portfolio_speedup_vs_baseline"`
	PortfolioSpeedupVsBestSingle float64      `json:"portfolio_speedup_vs_best_single"`
}

func (c *Client) FitRouterReport(features, latencies [][]float64, budget, fallback int, strategy string) (ShapeRouterReport, error) {
	if strategy == "" {
		strategy = "interpolate"
	}
	var out ShapeRouterReport
	err := c.Call("route_fit", map[string]any{
		"features":  features,
		"latencies": latencies,
		"budget":    budget,
		"fallback":  fallback,
		"strategy":  strategy,
	}, &out)
	return out, err
}

func (c *Client) SelectRouter(router map[string]any, features []float64, extrapolate bool) (int, error) {
	var out struct {
		Selected int `json:"selected"`
	}
	err := c.Call("route_select", map[string]any{
		"router":      router,
		"features":    features,
		"extrapolate": extrapolate,
	}, &out)
	return out.Selected, err
}

type AttentionWorkloadSpec struct {
	OpType              string   `json:"op_type"` // flash_mla | flash_attn | sparse_attn
	Batch               uint64   `json:"batch"`
	NumHeadsQ           uint64   `json:"num_heads_q"`
	NumHeadsKV          uint64   `json:"num_heads_kv"`
	SeqQ                uint64   `json:"seq_q"`
	SeqKV               uint64   `json:"seq_kv"`
	TopK                *uint64  `json:"top_k,omitempty"`
	HeadDimQK           uint64   `json:"head_dim_qk"`
	HeadDimV            uint64   `json:"head_dim_v"`
	DtypeBytes          uint64   `json:"dtype_bytes"`
	KVDtypeBytes        *uint64  `json:"kv_dtype_bytes,omitempty"`
	Causal              bool     `json:"causal"`
	MeasuredUs          float64  `json:"measured_us"`
	Tolerance           *float64 `json:"tolerance,omitempty"`
	HeadDimRoPE         *uint64  `json:"head_dim_rope,omitempty"`
	RoPEDtypeBytes      *uint64  `json:"rope_dtype_bytes,omitempty"`
	NumSplits           *uint64  `json:"num_splits,omitempty"`
	GatherAmplification *float64 `json:"gather_amplification,omitempty"`
	GridCTAs            *uint64  `json:"grid_ctas,omitempty"`
	ResidentCTAsPerCU   *uint64  `json:"resident_ctas_per_cu,omitempty"`
}

// CasePhysicsSpec supplies theoretical hardware/workload bounds per case so T2 verdicts
// are automatically cross-checked against ByteFloor and Roofline.
type CasePhysicsSpec struct {
	Flops              float64 `json:"flops,omitempty"`
	Bytes              float64 `json:"bytes,omitempty"`
	ReadBytes          float64 `json:"read_bytes,omitempty"`
	WriteBytes         float64 `json:"write_bytes,omitempty"`
	PeakGflops         float64 `json:"peak_gflops,omitempty"`
	BandwidthGbps      float64 `json:"bandwidth_gbps,omitempty"`
	ReadBandwidthGbps  float64 `json:"read_bandwidth_gbps,omitempty"`
	WriteBandwidthGbps float64 `json:"write_bandwidth_gbps,omitempty"`
	LaunchUs           float64 `json:"launch_us,omitempty"`
	Tolerance          float64 `json:"tolerance,omitempty"`
}

// PhysicsSpecFromAttentionWorkload mirrors crates/karsi-core/src/oracle.rs:attention_roofline
// to derive minimum directional HBM bytes and FLOPs for T2 physics checks.
func PhysicsSpecFromAttentionWorkload(spec AttentionWorkloadSpec) (CasePhysicsSpec, bool) {
	if spec.Batch == 0 || spec.NumHeadsQ == 0 || spec.NumHeadsKV == 0 ||
		spec.SeqQ == 0 || spec.SeqKV == 0 || spec.HeadDimQK == 0 ||
		spec.HeadDimV == 0 || spec.DtypeBytes == 0 {
		return CasePhysicsSpec{}, false
	}
	op := strings.ToLower(strings.TrimSpace(spec.OpType))
	var effKV float64
	switch op {
	case "sparse_attn", "flash_mla", "flash_attn":
		if op == "sparse_attn" && spec.TopK != nil {
			effKV = float64(max(uint64(1), min(*spec.TopK, spec.SeqKV)))
		} else if spec.Causal && spec.SeqQ > 1 {
			effKV = max(1.0, float64(spec.SeqKV)*0.5)
		} else {
			effKV = float64(spec.SeqKV)
		}
	default:
		return CasePhysicsSpec{}, false
	}
	b := float64(spec.Batch)
	hq := float64(spec.NumHeadsQ)
	hkv := float64(spec.NumHeadsKV)
	sq := float64(spec.SeqQ)
	dqk := float64(spec.HeadDimQK)
	dv := float64(spec.HeadDimV)
	db := float64(spec.DtypeBytes)
	kvDBVal := spec.DtypeBytes
	if spec.KVDtypeBytes != nil && *spec.KVDtypeBytes > 0 {
		kvDBVal = *spec.KVDtypeBytes
	}
	kvDB := float64(kvDBVal)

	flops := 2.0 * b * hq * sq * effKV * (dqk + dv)
	qBytes := b * hq * sq * dqk * db
	oBytes := b * hq * sq * dv * db
	gatherAmp := 1.0
	if spec.GatherAmplification != nil && !math.IsNaN(*spec.GatherAmplification) && !math.IsInf(*spec.GatherAmplification, 0) && *spec.GatherAmplification >= 1.0 {
		gatherAmp = *spec.GatherAmplification
	}
	splits := uint64(1)
	if spec.NumSplits != nil && *spec.NumSplits > 1 {
		splits = *spec.NumSplits
	}
	splitOverhead := 0.0
	if splits > 1 {
		splitOverhead = 2.0 * b * hq * sq * float64(splits) * (dv*4.0 + 4.0)
	}
	var mlaKVBytes float64
	if spec.HeadDimRoPE != nil {
		dRoPE := *spec.HeadDimRoPE
		if dRoPE > spec.HeadDimQK {
			dRoPE = spec.HeadDimQK
		}
		dNope := float64(spec.HeadDimQK - dRoPE)
		ropeDBVal := spec.DtypeBytes
		if spec.RoPEDtypeBytes != nil && *spec.RoPEDtypeBytes > 0 {
			ropeDBVal = *spec.RoPEDtypeBytes
		}
		scaleBytes := 0.0
		if kvDBVal == 1 {
			scaleBytes = math.Ceil(dNope/128.0) * 4.0
		}
		mlaKVBytes = b * effKV * (dNope*kvDB + float64(dRoPE)*float64(ropeDBVal) + scaleBytes)
	} else {
		mlaKVBytes = b * effKV * dqk * kvDB
	}
	splitHalf := 0.5 * splitOverhead
	writeHBM := oBytes + splitHalf
	var readHBM float64
	switch op {
	case "flash_mla":
		readHBM = qBytes + mlaKVBytes + splitHalf
	case "flash_attn":
		readHBM = qBytes + (b * hkv * effKV * (dqk + dv) * kvDB) + splitHalf
	case "sparse_attn":
		readHBM = qBytes + (b * hkv * effKV * (dqk + dv) * kvDB * gatherAmp) + (4.0 * b * sq * effKV) + splitHalf
	}
	tol := 0.05
	if spec.Tolerance != nil && !math.IsNaN(*spec.Tolerance) && !math.IsInf(*spec.Tolerance, 0) && *spec.Tolerance > 0 && *spec.Tolerance < 1.0 {
		tol = *spec.Tolerance
	}
	rBytes := math.Round(readHBM)
	totalBytes := math.Max(1.0, math.Round(readHBM+writeHBM))
	wBytes := math.Max(0.0, totalBytes-rBytes)
	if rBytes > totalBytes {
		rBytes = totalBytes
		wBytes = 0
	}
	return CasePhysicsSpec{
		Flops:      flops,
		Bytes:      totalBytes,
		ReadBytes:  rBytes,
		WriteBytes: wBytes,
		Tolerance:  tol,
	}, true
}

type AttentionRooflineReport struct {
	OpType               string          `json:"op_type"`
	EffectiveSeqKV       float64         `json:"effective_seq_kv"`
	FLOPs                float64         `json:"flops"`
	MinHBMBytes          uint64          `json:"min_hbm_bytes"`
	ArithmeticIntensity  float64         `json:"arithmetic_intensity"`
	ByteFloor            ByteFloorResult `json:"byte_floor"`
	Roofline             RooflineResult  `json:"roofline"`
	HeadroomUs           float64         `json:"headroom_us"`
	HeadroomPct          float64         `json:"headroom_pct"`
	Regime               string          `json:"regime"`
	SplitKVOverheadBytes uint64          `json:"split_kv_overhead_bytes"`
	WaveEfficiency       *float64        `json:"wave_efficiency,omitempty"`
	SuggestedNumSplits   *uint64         `json:"suggested_num_splits,omitempty"`
}

func (c *Client) AttentionRoofline(workload AttentionWorkloadSpec, arch ArchSpec) (AttentionRooflineReport, error) {
	var out AttentionRooflineReport
	err := c.Call("attention_roofline", map[string]any{
		"workload":  workload,
		"arch_spec": arch,
	}, &out)
	return out, err
}

type CompilerErrorItem struct {
	File     string `json:"file"`
	Line     int    `json:"line"`
	Col      int    `json:"col"`
	Severity string `json:"severity"`
	Message  string `json:"message"`
}

type CompilerResourceInfo struct {
	Name               string  `json:"name"`
	RegistersPerThread *uint64 `json:"registers_per_thread"`
	SGPRs              *uint64 `json:"sgprs"`
	AGPRs              *uint64 `json:"agprs,omitempty"`
	SmemBytes          uint64  `json:"smem_bytes"`
	SpillBytes         uint64  `json:"spill_bytes"`
	StaticMaxWarps     *uint64 `json:"static_max_warps,omitempty"`
}

type CompilerDiagReport struct {
	Ptxas                 PtxasReport            `json:"ptxas"`
	GenericResources      []CompilerResourceInfo `json:"generic_resources"`
	HasSpills             bool                   `json:"has_spills"`
	MaxRegistersPerThread *uint64                `json:"max_registers_per_thread"`
	TotalErrors           int                    `json:"total_errors"`
	Errors                []CompilerErrorItem    `json:"errors"`
	CompressedDigest      string                 `json:"compressed_digest"`
	OmittedLines          int                    `json:"omitted_lines"`
	MMAInstCount          *uint64                `json:"mma_inst_count,omitempty"`
}

func (c *Client) ParseCompilerDiag(stderr string, maxErrors int) (CompilerDiagReport, error) {
	if maxErrors <= 0 {
		maxErrors = 8
	}
	var out CompilerDiagReport
	err := c.Call("parse_compiler_diag", map[string]any{
		"stderr":     stderr,
		"max_errors": maxErrors,
	}, &out)
	return out, err
}

// --- v0.7 Resource Diff & Numerical Diagnostics IPC types ---

type ResourceDiffReport struct {
	ControlRegs           *uint64  `json:"control_regs"`
	CandidateRegs         *uint64  `json:"candidate_regs"`
	DeltaRegs             *int64   `json:"delta_regs"`
	ControlSmemBytes      uint64   `json:"control_smem_bytes"`
	CandidateSmemBytes    uint64   `json:"candidate_smem_bytes"`
	DeltaSmemBytes        int64    `json:"delta_smem_bytes"`
	ControlSpillBytes     uint64   `json:"control_spill_bytes"`
	CandidateSpillBytes   uint64   `json:"candidate_spill_bytes"`
	DeltaSpillBytes       int64    `json:"delta_spill_bytes"`
	ControlOccupancyPct   *float64 `json:"control_occupancy_pct"`
	CandidateOccupancyPct *float64 `json:"candidate_occupancy_pct"`
	DeltaOccupancyPct     *float64 `json:"delta_occupancy_pct"`
	ControlResidentCTAs   *uint64  `json:"control_resident_ctas"`
	CandidateResidentCTAs *uint64  `json:"candidate_resident_ctas"`
	RegressedSpill        bool     `json:"regressed_spill"`
	RegressedOccupancy    bool     `json:"regressed_occupancy"`
	Summary               string   `json:"summary"`
}

func (c *Client) DiffCompilerResources(controlStderr, candidateStderr string, arch *ArchSpec, threadsPerBlock, gridCTAs *uint64) (ResourceDiffReport, error) {
	payload := map[string]any{
		"control_stderr":   controlStderr,
		"candidate_stderr": candidateStderr,
	}
	if arch != nil {
		payload["arch_spec"] = arch
	}
	if threadsPerBlock != nil {
		payload["threads_per_block"] = *threadsPerBlock
	}
	if gridCTAs != nil {
		payload["grid_ctas"] = *gridCTAs
	}
	var out ResourceDiffReport
	err := c.Call("diff_compiler_resources", payload, &out)
	return out, err
}

type NumericalDiagRequest struct {
	CheckStderr    string    `json:"check_stderr,omitempty"`
	Actual         []float64 `json:"actual,omitempty"`
	Expected       []float64 `json:"expected,omitempty"`
	TargetWarpSize *uint64   `json:"target_warp_size,omitempty"`
}

type NumericalDiagReport struct {
	Category   string   `json:"category"`
	Confidence string   `json:"confidence"`
	Summary    string   `json:"summary"`
	Hints      []string `json:"hints"`
}

func (c *Client) DiagnoseNumerical(req NumericalDiagRequest) (NumericalDiagReport, error) {
	var out NumericalDiagReport
	err := c.Call("diagnose_numerical", req, &out)
	return out, err
}

// IrDiagReport summarizes counter-free static diagnosis of lowered IR (PTX/LLVM/TTGIR/AMDGCN/SASS/RISC-V V).
type IrDiagReport struct {
	Format                   string   `json:"format"`
	TotalOps                 int      `json:"total_ops"`
	SyncBarrierCount         int      `json:"sync_barrier_count"`
	MinVecLoadBits           *uint32  `json:"min_vec_load_bits,omitempty"`
	MaxVecLoadBits           *uint32  `json:"max_vec_load_bits,omitempty"`
	ScalarOpCount            int      `json:"scalar_op_count"`
	ScalarOpRatio            float64  `json:"scalar_op_ratio"`
	SpillOpCount             int      `json:"spill_op_count"`
	FalseWARCount            int      `json:"false_war_count"`
	FalseWAWCount            int      `json:"false_waw_count"`
	UniquePhysRegs           int      `json:"unique_phys_regs"`
	MaxDepChainDepth         int      `json:"max_dep_chain_depth"`
	CrossUnitInterleaveRatio float64  `json:"cross_unit_interleave_ratio"`
	MaxLiveRangeSpan         int      `json:"max_live_range_span"`
	ProbeOpportunities       []string `json:"probe_opportunities,omitempty"`
	MTRegs                   *uint64  `json:"mtregs,omitempty"`
	STRegs                   *uint64  `json:"stregs,omitempty"`
	WSMBytes                 *uint64  `json:"wsm_bytes,omitempty"`
	SpillBytes               *uint64  `json:"spill_bytes,omitempty"`
	MMAInstCount             *uint64  `json:"mma_inst_count,omitempty"`
	AvgGvmcntWaitDistance    *float64 `json:"avg_gvmcnt_wait_distance,omitempty"`
	MinGvmcntWaitDistance    *int     `json:"min_gvmcnt_wait_distance,omitempty"`
	DominantBound            string   `json:"dominant_bound"`
	Summary                  string   `json:"summary"`
	Hints                    []string `json:"hints"`
}

// IrDiffReport compares control and candidate lowered IR for PAIR-V realization and false dependences.
type IrDiffReport struct {
	Format                     string       `json:"format"`
	IntendedFamily             string       `json:"intended_family"`
	IRNoOp                     bool         `json:"ir_noop"`
	TransformationRealized     bool         `json:"transformation_realized"`
	FalseDepBlocking           bool         `json:"false_dep_blocking"`
	DeltaFalseWAR              int64        `json:"delta_false_war"`
	DeltaFalseWAW              int64        `json:"delta_false_waw"`
	DeltaDepDepth              int64        `json:"delta_dep_depth"`
	DeltaInterleaveRatio       float64      `json:"delta_interleave_ratio"`
	DeltaLiveRangeSpan         int64        `json:"delta_live_range_span"`
	DeltaSpillOps              int64        `json:"delta_spill_ops"`
	DeltaMTRegs                *int64       `json:"delta_mtregs,omitempty"`
	DeltaWSMBytes              *int64       `json:"delta_wsm_bytes,omitempty"`
	DeltaSpillBytes            *int64       `json:"delta_spill_bytes,omitempty"`
	DeltaMMACount              *int64       `json:"delta_mma_count,omitempty"`
	DeltaMinGvmcntWaitDistance *int64       `json:"delta_min_gvmcnt_wait_distance,omitempty"`
	UnrealizedReason           string       `json:"unrealized_reason,omitempty"`
	Control                    IrDiagReport `json:"control"`
	Candidate                  IrDiagReport `json:"candidate"`
	Summary                    string       `json:"summary"`
	Hints                      []string     `json:"hints"`
}

func (c *Client) DiagnoseIR(irText, formatHint string) (IrDiagReport, error) {
	payload := map[string]any{
		"ir_text": irText,
	}
	if formatHint != "" {
		payload["format_hint"] = formatHint
	}
	var out IrDiagReport
	err := c.Call("diagnose_ir", payload, &out)
	return out, err
}

func (c *Client) DiffLoweredIR(controlIR, candidateIR, formatHint, intendedFamily string) (IrDiffReport, error) {
	payload := map[string]any{
		"control_ir":   controlIR,
		"candidate_ir": candidateIR,
	}
	if formatHint != "" {
		payload["format_hint"] = formatHint
	}
	if intendedFamily != "" {
		payload["intended_family"] = intendedFamily
	}
	var out IrDiffReport
	err := c.Call("diag_ir_diff", payload, &out)
	return out, err
}

type MonitorLossResult struct {
	N         int     `json:"n"`
	MeanLoss  float64 `json:"mean_loss"`
	EAlarm    float64 `json:"e_alarm"`
	ECert     float64 `json:"e_cert"`
	Alarmed   bool    `json:"alarmed"`
	Certified bool    `json:"certified"`
}

func (c *Client) MonitorLoss(losses []float64, alpha, delta float64) (MonitorLossResult, error) {
	var out MonitorLossResult
	err := c.Call("monitor_loss", map[string]any{
		"losses": losses,
		"alpha":  alpha,
		"delta":  delta,
	}, &out)
	return out, err
}
