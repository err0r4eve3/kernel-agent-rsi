package harness

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

const (
	// OperatorContractSchemaV1 identifies structured operator preconditions & micro-counterexample suites.
	OperatorContractSchemaV1 = "karsi-op-contract/v1"
	defaultMicroTimeoutMs    = 15000
	microSkipExitCode        = 77
)

// PreconditionSpec states one formal shape, indexing, numerical, or purity contract of an operator.
type PreconditionSpec struct {
	ID                 string `json:"id"`
	Category           string `json:"category"`
	Statement          string `json:"statement"`
	StaticPattern      string `json:"static_pattern,omitempty"`
	StaticMustNotMatch bool   `json:"static_must_not_match,omitempty"`
}

// MicroCounterexampleSpec defines one millisecond-scale edge-case probe mapped to a formal precondition.
type MicroCounterexampleSpec struct {
	Name           string   `json:"name"`
	PreconditionID string   `json:"precondition_id"`
	Summary        string   `json:"summary,omitempty"`
	CheckCmd       []string `json:"check_cmd,omitempty"`
	ScriptBody     string   `json:"script_body,omitempty"`
	TimeoutMillis  int      `json:"timeout_ms,omitempty"`
	// SubCases names the probes that one script runs in a single process. See attributeMicroFailure.
	SubCases []MicroSubCase `json:"sub_cases,omitempty"`
}

// MicroSubCase maps one probe inside a suite script to the precondition that it tests.
type MicroSubCase struct {
	Name           string `json:"name"`
	PreconditionID string `json:"precondition_id"`
}

// OperatorContract bundles formal preconditions and process-isolated micro-counterexamples for one operator.
type OperatorContract struct {
	Schema               string                    `json:"schema"`
	Task                 string                    `json:"task"`
	Signature            string                    `json:"signature,omitempty"`
	RunnerCmd            []string                  `json:"runner_cmd,omitempty"`
	Preconditions        []PreconditionSpec        `json:"preconditions"`
	MicroCases           []MicroCounterexampleSpec `json:"micro_cases,omitempty"`
	ControlVerifiedSHA   string                    `json:"control_verified_sha256,omitempty"`
	VerifiedChampionSHAs []string                  `json:"verified_champion_sha256s,omitempty"`
	SourceOrigin         string                    `json:"source_origin,omitempty"`
	UpdatedAt            string                    `json:"updated_at"`
	SHA256               string                    `json:"sha256"`
	// interpreter replaces a bare python in RunnerCmd. It belongs to the host, so the digest leaves it out.
	interpreter string
}

// ErrContractUnverified means that nothing refuted the contract, but some of its checks did not run.
var ErrContractUnverified = errors.New("operator contract is not verified")

// WithInterpreter returns a copy that runs its Python probes with python. An empty python changes nothing.
func (c *OperatorContract) WithInterpreter(python string) *OperatorContract {
	if c == nil || python == "" {
		return c
	}
	out := *c
	out.interpreter = python
	return &out
}

// MicroEvalReport captures the outcome of static precondition checks and isolated micro-counterexample probes.
type MicroEvalReport struct {
	Passed                 bool   `json:"passed"`
	Stage                  string `json:"stage,omitempty"` // static | micro
	CasesRun               int    `json:"cases_run"`
	CasesSkipped           int    `json:"cases_skipped,omitempty"`
	FailedCase             string `json:"failed_case,omitempty"`
	ViolatedPreconditionID string `json:"violated_precondition_id,omitempty"`
	PreconditionStatement  string `json:"precondition_statement,omitempty"`
	Diagnostic             string `json:"diagnostic,omitempty"`
	ElapsedMillis          int64  `json:"elapsed_ms"`
	// Unverified tells why a report without a failure proves nothing, for example because probes were skipped.
	Unverified string `json:"unverified,omitempty"`
}

// Verified reports whether every check of the contract ran and passed. Passed alone only means "not refuted":
// it lets a candidate go on to the full check, and must never be recorded as evidence.
func (r MicroEvalReport) Verified() bool { return r.Passed && r.Unverified == "" }

// SummaryLine formats a single-line whitebox diagnosis suitable for funnel Reason and campaign submit receipts.
func (r MicroEvalReport) SummaryLine() string {
	if r.Passed && r.Unverified != "" {
		return fmt.Sprintf("T1-micro not verified (%d probe(s) ran, %d skipped): %s", r.CasesRun, r.CasesSkipped, r.Unverified)
	}
	if r.Passed {
		return fmt.Sprintf("T1-micro passed (%d counterexample probe(s) in %dms)", r.CasesRun, r.ElapsedMillis)
	}
	var parts []string
	if r.FailedCase != "" {
		parts = append(parts, fmt.Sprintf("micro-counterexample %q failed", r.FailedCase))
	} else {
		parts = append(parts, "formal static precondition failed")
	}
	if r.ViolatedPreconditionID != "" {
		if r.PreconditionStatement != "" {
			parts = append(parts, fmt.Sprintf("violated %s (%s)", r.ViolatedPreconditionID, r.PreconditionStatement))
		} else {
			parts = append(parts, fmt.Sprintf("violated %s", r.ViolatedPreconditionID))
		}
	}
	msg := "[Whitebox Micro-Counterexample] " + strings.Join(parts, " — ")
	if diag := strings.TrimSpace(r.Diagnostic); diag != "" {
		msg += ": " + diag
	}
	return msg
}

func computeContractDigest(c OperatorContract) (string, error) {
	c.SHA256 = ""
	c.UpdatedAt = ""
	raw, err := json.Marshal(c)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:]), nil
}

// ValidateOperatorContract checks structural integrity and static regex compilation.
func ValidateOperatorContract(c OperatorContract) error {
	if c.Schema != "" && c.Schema != OperatorContractSchemaV1 {
		return fmt.Errorf("unsupported operator contract schema %q (want %s)", c.Schema, OperatorContractSchemaV1)
	}
	if strings.TrimSpace(c.Task) == "" {
		return errors.New("operator contract task must be nonempty")
	}
	if len(c.Preconditions) == 0 && len(c.MicroCases) == 0 {
		return errors.New("operator contract must contain at least one precondition or micro_case")
	}
	knownPre := make(map[string]bool, len(c.Preconditions))
	for _, p := range c.Preconditions {
		if strings.TrimSpace(p.ID) == "" || strings.TrimSpace(p.Statement) == "" {
			return fmt.Errorf("precondition %+v must have nonempty id and statement", p)
		}
		if p.StaticPattern != "" {
			if _, err := regexp.Compile(p.StaticPattern); err != nil {
				return fmt.Errorf("precondition %s invalid static_pattern: %w", p.ID, err)
			}
		}
		knownPre[p.ID] = true
	}
	for _, mc := range c.MicroCases {
		if strings.TrimSpace(mc.Name) == "" {
			return errors.New("micro_case name must be nonempty")
		}
		if len(mc.CheckCmd) == 0 && strings.TrimSpace(mc.ScriptBody) == "" {
			return fmt.Errorf("micro_case %q must define check_cmd or script_body", mc.Name)
		}
		if mc.PreconditionID != "" && len(knownPre) > 0 && !knownPre[mc.PreconditionID] {
			return fmt.Errorf("micro_case %q references unknown precondition_id %q", mc.Name, mc.PreconditionID)
		}
		for _, sc := range mc.SubCases {
			if strings.TrimSpace(sc.Name) == "" || !knownPre[sc.PreconditionID] {
				return fmt.Errorf("micro_case %q has a sub_case %q with unknown precondition_id %q", mc.Name, sc.Name, sc.PreconditionID)
			}
		}
	}
	return nil
}

// LoadOperatorContract reads and validates an OperatorContract JSON file from path.
func LoadOperatorContract(path string) (*OperatorContract, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c OperatorContract
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("parse operator contract %s: %w", path, err)
	}
	if c.Schema == "" {
		c.Schema = OperatorContractSchemaV1
	}
	c.Task = memory.CanonicalTaskName(c.Task)
	if err := ValidateOperatorContract(c); err != nil {
		return nil, fmt.Errorf("invalid operator contract %s: %w", path, err)
	}
	sum, derr := computeContractDigest(c)
	if derr != nil {
		return nil, fmt.Errorf("digest operator contract %s: %w", path, derr)
	}
	if strings.TrimSpace(c.SHA256) == "" {
		c.SHA256 = sum
	} else if !strings.EqualFold(strings.TrimSpace(c.SHA256), sum) {
		return nil, fmt.Errorf("tampered operator contract %s: sha256=%s does not match computed digest %s", path, c.SHA256, sum)
	}
	return &c, nil
}

// LoadOperatorContractBySHA locates and verifies an OperatorContract across <runtimeRoot>/contracts/
// and shipped adapter contracts by its canonical content SHA-256.
func LoadOperatorContractBySHA(runtimeRoot, wantSHA string) (*OperatorContract, string, error) {
	want := strings.ToLower(strings.TrimSpace(wantSHA))
	if want == "" {
		return nil, "", errors.New("contract sha256 must be nonempty")
	}
	var dirs []string
	if !store.IsDisabledPath(runtimeRoot) {
		dirs = append(dirs, store.ContractsDir(runtimeRoot))
	}
	for _, root := range contractSearchRoots() {
		dirs = append(dirs,
			filepath.Join(root, "examples", "flashinfer_trace_adapter", "contracts"),
			filepath.Join(root, "examples", "atrex_triton_adapter", "contracts"),
		)
	}
	seen := make(map[string]bool)
	for _, dir := range dirs {
		cleanDir := filepath.Clean(dir)
		if seen[cleanDir] {
			continue
		}
		seen[cleanDir] = true
		entries, err := os.ReadDir(cleanDir)
		if err != nil {
			continue
		}
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".json") {
				continue
			}
			p := filepath.Join(cleanDir, ent.Name())
			c, lerr := LoadOperatorContract(p)
			if lerr != nil {
				continue
			}
			if strings.EqualFold(c.SHA256, want) {
				return c, p, nil
			}
		}
	}
	return nil, "", fmt.Errorf("operator contract with sha256 %s not found", want)
}

// SaveOperatorContract normalizes, hashes, and atomically writes an OperatorContract to path.
func SaveOperatorContract(path string, c OperatorContract) (OperatorContract, error) {
	c.Schema = OperatorContractSchemaV1
	c.Task = memory.CanonicalTaskName(c.Task)
	if err := ValidateOperatorContract(c); err != nil {
		return OperatorContract{}, err
	}
	slices.Sort(c.VerifiedChampionSHAs)
	c.VerifiedChampionSHAs = slices.Compact(c.VerifiedChampionSHAs)
	sum, err := computeContractDigest(c)
	if err != nil {
		return OperatorContract{}, err
	}
	c.SHA256 = sum
	c.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return OperatorContract{}, err
	}
	b, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return OperatorContract{}, err
	}
	if err := proc.WriteFileAtomic(path, append(b, '\n'), 0o644); err != nil {
		return OperatorContract{}, err
	}
	return c, nil
}

// DiscoverOperatorContract locates an operator contract across <runtimeRoot>/contracts/<task>.json,
// <dir(controlPath)>/contracts/<task>.json, <dir(controlPath)>/contract.json, shipped adapter contracts,
// or by 64-hex SHA-256 when explicitTask is a contract digest (or "sha256:<hex>").
func DiscoverOperatorContract(runtimeRoot, controlPath, explicitTask string) (*OperatorContract, string, error) {
	rawExplicit := strings.TrimSpace(explicitTask)
	if hexPart, ok := strings.CutPrefix(strings.ToLower(rawExplicit), "sha256:"); ok && len(hexPart) == 64 && isHexString(hexPart) {
		return LoadOperatorContractBySHA(runtimeRoot, hexPart)
	}
	if len(rawExplicit) == 64 && isHexString(rawExplicit) {
		if bySHA, p, err := LoadOperatorContractBySHA(runtimeRoot, rawExplicit); err == nil && bySHA != nil {
			return bySHA, p, nil
		}
	}
	task := memory.CanonicalTaskName(explicitTask)
	if task == "" && strings.TrimSpace(controlPath) != "" {
		base := memory.CanonicalTaskName(controlPath)
		if len(base) != 64 || !isHexString(base) {
			task = base
		}
	}
	var candidates []string
	if task != "" && !store.IsDisabledPath(runtimeRoot) {
		candidates = append(candidates, store.ContractPath(runtimeRoot, task))
	}
	if strings.TrimSpace(controlPath) != "" {
		ctrlDir := filepath.Dir(controlPath)
		if task != "" {
			candidates = append(candidates, filepath.Join(ctrlDir, "contracts", task+".json"))
		}
		candidates = append(candidates, filepath.Join(ctrlDir, "contract.json"))
	}
	if task != "" {
		for _, root := range contractSearchRoots() {
			candidates = append(candidates,
				filepath.Join(root, "examples", "flashinfer_trace_adapter", "contracts", task+".json"),
				filepath.Join(root, "examples", "atrex_triton_adapter", "contracts", task+".json"),
			)
		}
	}
	seen := make(map[string]bool, len(candidates))
	for _, cand := range candidates {
		clean := filepath.Clean(cand)
		if seen[clean] {
			continue
		}
		seen[clean] = true
		if _, err := os.Stat(clean); err != nil {
			continue
		}
		c, err := LoadOperatorContract(clean)
		if err != nil {
			return nil, clean, err
		}
		if task != "" && c.Task != task {
			continue
		}
		return c, clean, nil
	}
	return nil, "", nil
}

// DiscoverOperatorContractOrNil returns the discovered contract or nil when none is registered.
func DiscoverOperatorContractOrNil(runtimeRoot, controlPath, explicitTask string) *OperatorContract {
	c, _, err := DiscoverOperatorContract(runtimeRoot, controlPath, explicitTask)
	if err != nil {
		return nil
	}
	return c
}

func contractSearchRoots() []string {
	var roots []string
	if cwd, err := os.Getwd(); err == nil && cwd != "" {
		roots = append(roots, cwd, filepath.Join(cwd, ".."), filepath.Join(cwd, "..", ".."))
	}
	if exe, err := os.Executable(); err == nil && exe != "" {
		ed := filepath.Dir(exe)
		roots = append(roots, ed, filepath.Join(ed, ".."))
	}
	return roots
}

func isHexString(s string) bool {
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if !((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F')) {
			return false
		}
	}
	return len(s) > 0
}

func (c *OperatorContract) preconditionStatement(id string) string {
	for _, p := range c.Preconditions {
		if p.ID == id {
			return p.Statement
		}
	}
	return ""
}

var ctrlContractCompatCache sync.Map // key: contract digest, control digest and interpreter -> bool

func isControlCompatibleWithContract(ctx context.Context, c *OperatorContract, controlPath, workDir string) bool {
	if c == nil || strings.TrimSpace(controlPath) == "" {
		return true
	}
	ctrlSHA, err := fileSHA256Hex(controlPath)
	if err != nil {
		return true
	}
	if c.ControlVerifiedSHA != "" && c.ControlVerifiedSHA == ctrlSHA {
		return true
	}
	// The ratchet passes one-check contracts without a stored digest, so the key needs a computed one.
	digest, err := computeContractDigest(*c)
	if err != nil {
		return false
	}
	cacheKey := digest + ":" + ctrlSHA + ":" + c.interpreter
	if v, ok := ctrlContractCompatCache.Load(cacheKey); ok {
		return v.(bool)
	}
	rep, infraFailure, rerr := runMicroCounterexamplesDetailed(ctx, c, controlPath, controlPath, workDir)
	if rerr != nil || infraFailure || ctx.Err() != nil { // a cancelled, timed-out or unstarted probe says nothing about compatibility
		return true
	}
	ctrlContractCompatCache.Store(cacheKey, rep.Passed)
	return rep.Passed
}

// RunMicroCounterexamples executes static precondition checks followed by process-isolated
// micro-counterexample probes via internal/proc.RunIsolated. When controlPath is a distinct
// baseline file that does not itself satisfy an unpinned fallback contract, the mismatched
// fallback contract is skipped so synthetic or custom-signature operators never suffer false positives.
func RunMicroCounterexamples(ctx context.Context, c *OperatorContract, controlPath, candidatePath, workDir string) (MicroEvalReport, error) {
	if c == nil {
		return MicroEvalReport{Passed: true}, nil
	}
	if strings.TrimSpace(controlPath) != "" && filepath.Clean(controlPath) != filepath.Clean(candidatePath) {
		if !isControlCompatibleWithContract(ctx, c, controlPath, workDir) {
			return MicroEvalReport{
				Passed:       true,
				Stage:        "skipped_incompatible_control",
				CasesSkipped: len(c.MicroCases),
				Unverified:   "the control itself fails this contract, so no check ran",
			}, nil
		}
	}
	return runMicroCounterexamplesRaw(ctx, c, controlPath, candidatePath, workDir)
}

func runMicroCounterexamplesRaw(ctx context.Context, c *OperatorContract, controlPath, candidatePath, workDir string) (MicroEvalReport, error) {
	rep, _, err := runMicroCounterexamplesDetailed(ctx, c, controlPath, candidatePath, workDir)
	return rep, err
}

func runMicroCounterexamplesDetailed(ctx context.Context, c *OperatorContract, controlPath, candidatePath, workDir string) (MicroEvalReport, bool, error) {
	if c == nil {
		return MicroEvalReport{Passed: true}, false, nil
	}
	start := time.Now()
	candBytes, err := os.ReadFile(candidatePath)
	if err != nil {
		return MicroEvalReport{}, false, err
	}
	candSrc := string(candBytes)
	checks := len(c.MicroCases)
	for _, p := range c.Preconditions {
		if strings.TrimSpace(p.StaticPattern) == "" {
			continue
		}
		checks++
		re, cerr := regexp.Compile(p.StaticPattern)
		if cerr != nil {
			return MicroEvalReport{}, false, cerr
		}
		matched := re.MatchString(candSrc)
		if p.StaticMustNotMatch && matched {
			return MicroEvalReport{
				Passed:                 false,
				Stage:                  "static",
				ViolatedPreconditionID: p.ID,
				PreconditionStatement:  p.Statement,
				Diagnostic:             fmt.Sprintf("candidate matched forbidden static pattern /%s/", p.StaticPattern),
				ElapsedMillis:          time.Since(start).Milliseconds(),
			}, false, nil
		}
		if !p.StaticMustNotMatch && !matched {
			return MicroEvalReport{
				Passed:                 false,
				Stage:                  "static",
				ViolatedPreconditionID: p.ID,
				PreconditionStatement:  p.Statement,
				Diagnostic:             fmt.Sprintf("candidate missed required static pattern /%s/", p.StaticPattern),
				ElapsedMillis:          time.Since(start).Milliseconds(),
			}, false, nil
		}
	}

	if len(c.MicroCases) == 0 {
		rep := MicroEvalReport{Passed: true, Stage: "static", ElapsedMillis: time.Since(start).Milliseconds()}
		if checks == 0 {
			rep.Unverified = "the contract has no static pattern and no probe"
		}
		return rep, false, nil
	}
	if strings.TrimSpace(workDir) == "" {
		tmp, terr := os.MkdirTemp("", "karsi-micro-*")
		if terr != nil {
			return MicroEvalReport{}, false, terr
		}
		defer os.RemoveAll(tmp)
		workDir = tmp
	}
	probeDir := filepath.Join(workDir, "micro-probes")
	if err := os.MkdirAll(probeDir, 0o755); err != nil {
		return MicroEvalReport{}, false, err
	}
	absCtrl, err := filepath.Abs(controlPath)
	if err != nil {
		absCtrl = controlPath
	}
	absCand, err := filepath.Abs(candidatePath)
	if err != nil {
		absCand = candidatePath
	}

	var ran, skipped int
	for _, mc := range c.MicroCases {
		scriptPath := ""
		if strings.TrimSpace(mc.ScriptBody) != "" {
			sum := sha256.Sum256([]byte(mc.ScriptBody))
			ext := ".sh"
			if strings.EqualFold(filepath.Ext(candidatePath), ".py") || (len(c.RunnerCmd) > 0 && strings.Contains(c.RunnerCmd[0], "python")) {
				ext = ".py"
			}
			scriptPath = filepath.Join(probeDir, "probe-"+hex.EncodeToString(sum[:8])+ext)
			if _, serr := os.Stat(scriptPath); serr != nil {
				if werr := proc.WriteFileAtomic(scriptPath, []byte(mc.ScriptBody), 0o755); werr != nil {
					return MicroEvalReport{}, false, werr
				}
			}
		}
		argv := buildMicroArgv(c, mc, absCtrl, absCand, scriptPath, probeDir)
		if len(argv) == 0 {
			skipped++
			continue
		}
		timeoutMs := mc.TimeoutMillis
		if timeoutMs <= 0 {
			timeoutMs = defaultMicroTimeoutMs
		}
		res, rerr := proc.RunIsolated(ctx, proc.RunOptions{
			Command: argv,
			Dir:     probeDir,
			Env:     []string{"KARSI_MICRO_PROBE=1"},
			Timeout: time.Duration(timeoutMs) * time.Millisecond,
		})
		timedOut := errors.Is(rerr, context.DeadlineExceeded)
		var startErr *proc.StartError
		infraFailure := timedOut || errors.As(rerr, &startErr)
		if res.ExitCode == microSkipExitCode && !timedOut {
			skipped++
			continue
		}
		ran++
		if rerr != nil || timedOut || res.ExitCode != 0 {
			diag := strings.TrimSpace(string(res.Stderr))
			if out := strings.TrimSpace(string(res.Stdout)); out != "" {
				if diag != "" {
					diag = out + " | " + diag
				} else {
					diag = out
				}
			}
			if timedOut {
				diag = fmt.Sprintf("timed out after %dms (%s)", timeoutMs, diag)
			} else if diag == "" && rerr != nil {
				diag = rerr.Error()
			}
			failedCase, preID := c.attributeMicroFailure(mc, string(res.Stderr))
			if len(diag) > 600 {
				diag = diag[:600] + "..."
			}
			if mc.Summary != "" && diag != "" {
				diag = mc.Summary + " -> " + diag
			} else if diag == "" {
				diag = mc.Summary
			}
			return MicroEvalReport{
				Passed:                 false,
				Stage:                  "micro",
				CasesRun:               ran,
				CasesSkipped:           skipped,
				FailedCase:             failedCase,
				ViolatedPreconditionID: preID,
				PreconditionStatement:  c.preconditionStatement(preID),
				Diagnostic:             diag,
				ElapsedMillis:          time.Since(start).Milliseconds(),
			}, infraFailure, nil
		}
	}
	rep := MicroEvalReport{
		Passed:        true,
		Stage:         "micro",
		CasesRun:      ran,
		CasesSkipped:  skipped,
		ElapsedMillis: time.Since(start).Milliseconds(),
	}
	if skipped > 0 {
		rep.Unverified = "probes were skipped, usually because the interpreter has no torch or no GPU"
	}
	return rep, false, nil
}

// attributeMicroFailure reads which probe failed and which precondition it tests from the stderr of a probe.
// A failure line is "[<precondition id>: ][<sub-case name>: ]<message>", and the last such line counts. The
// labels of the micro-case itself are the fallback.
func (c *OperatorContract) attributeMicroFailure(mc MicroCounterexampleSpec, stderr string) (caseName, preID string) {
	lines := strings.Split(stderr, "\n")
	for _, line := range slices.Backward(lines) {
		caseName, preID = mc.Name, ""
		found := false
		for {
			label, rest, ok := strings.Cut(strings.TrimSpace(line), ": ")
			if !ok {
				break
			}
			if preID == "" && c.preconditionStatement(label) != "" {
				preID = label
			} else if i := slices.IndexFunc(mc.SubCases, func(sc MicroSubCase) bool { return sc.Name == label }); i >= 0 {
				caseName = label
				if preID == "" {
					preID = mc.SubCases[i].PreconditionID
				}
			} else {
				break
			}
			found, line = true, rest
		}
		if found {
			return caseName, preID
		}
	}
	return mc.Name, mc.PreconditionID
}

func buildMicroArgv(c *OperatorContract, mc MicroCounterexampleSpec, ctrlPath, candPath, scriptPath, workDir string) []string {
	tpl := mc.CheckCmd
	if len(tpl) == 0 && scriptPath != "" {
		if len(c.RunnerCmd) > 0 {
			tpl = c.RunnerCmd
		} else if strings.HasSuffix(scriptPath, ".py") {
			tpl = []string{"python3", "{script}", "--control", "{control}", "--candidate", "{candidate}", "--case", "{case_name}"}
		} else {
			tpl = []string{"sh", "{script}", "{control}", "{candidate}", "{case_name}"}
		}
	}
	repl := strings.NewReplacer(
		"{control}", ctrlPath,
		"{candidate}", candPath,
		"{script}", scriptPath,
		"{work_dir}", workDir,
		"{case_name}", mc.Name,
	)
	out := make([]string, len(tpl))
	for i, arg := range tpl {
		out[i] = repl.Replace(arg)
	}
	if len(out) > 0 && c.interpreter != "" && (out[0] == "python3" || out[0] == "python") {
		out[0] = c.interpreter
	}
	return out
}

func fileSHA256Hex(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}

// VerifyContractZeroFP gates an OperatorContract against the baseline/reference control source and
// every supplied CONFIRMED champion kernel, rejecting any contract with >0 false positives. It records the digest
// of a source only when every check ran on it, and returns ErrContractUnverified when a check did not run.
func VerifyContractZeroFP(ctx context.Context, c *OperatorContract, controlPath string, championPaths []string, workDir string) error {
	if c == nil {
		return errors.New("nil operator contract")
	}
	if err := ValidateOperatorContract(*c); err != nil {
		return err
	}
	unverified := ""
	if strings.TrimSpace(controlPath) != "" {
		rep, err := RunMicroCounterexamples(ctx, c, controlPath, controlPath, workDir)
		if err != nil {
			return fmt.Errorf("verify control %s: %w", controlPath, err)
		}
		if !rep.Passed {
			return fmt.Errorf("contract false-positive on baseline/reference control (%s)", rep.SummaryLine())
		}
		if !rep.Verified() {
			unverified = "control: " + rep.SummaryLine()
		} else if sha, serr := fileSHA256Hex(controlPath); serr == nil {
			c.ControlVerifiedSHA = sha
		}
	}
	for _, champ := range championPaths {
		if strings.TrimSpace(champ) == "" {
			continue
		}
		ctrl := controlPath
		if strings.TrimSpace(ctrl) == "" {
			ctrl = champ
		}
		rep, err := RunMicroCounterexamples(ctx, c, ctrl, champ, workDir)
		if err != nil {
			return fmt.Errorf("verify champion %s: %w", champ, err)
		}
		if !rep.Passed {
			return fmt.Errorf("contract false-positive on CONFIRMED champion %s (%s)", filepath.Base(champ), rep.SummaryLine())
		}
		if !rep.Verified() {
			unverified = "champion " + filepath.Base(champ) + ": " + rep.SummaryLine()
		} else if sha, serr := fileSHA256Hex(champ); serr == nil && !slices.Contains(c.VerifiedChampionSHAs, sha) {
			c.VerifiedChampionSHAs = append(c.VerifiedChampionSHAs, sha)
		}
	}
	slices.Sort(c.VerifiedChampionSHAs)
	if unverified != "" {
		return fmt.Errorf("%w: %s", ErrContractUnverified, unverified)
	}
	return nil
}

// RatchetContractAgainstChampion prunes any static precondition or micro-case that false-positives on a
// newly CONFIRMED champion kernel. It records the champion's SHA-256 only when every remaining check ran.
func RatchetContractAgainstChampion(ctx context.Context, c *OperatorContract, controlPath, championPath, workDir string) (pruned []string, changed bool, err error) {
	if c == nil || strings.TrimSpace(championPath) == "" {
		return nil, false, nil
	}
	champSHA, serr := fileSHA256Hex(championPath)
	if serr != nil {
		return nil, false, serr
	}
	if slices.Contains(c.VerifiedChampionSHAs, champSHA) {
		return nil, false, nil
	}
	verified := 0
	allRan := true
	var keptPre []PreconditionSpec
	for _, p := range c.Preconditions {
		if strings.TrimSpace(p.StaticPattern) == "" {
			keptPre = append(keptPre, p)
			continue
		}
		single := OperatorContract{Task: c.Task, Preconditions: []PreconditionSpec{p}, interpreter: c.interpreter}
		rep, rerr := RunMicroCounterexamples(ctx, &single, controlPath, championPath, workDir)
		if rerr != nil {
			return pruned, changed, rerr
		}
		if !rep.Passed {
			pruned = append(pruned, "precondition:"+p.ID)
			p.StaticPattern = ""
			p.StaticMustNotMatch = false
			changed = true
		} else if rep.Verified() {
			verified++
		} else {
			allRan = false
		}
		keptPre = append(keptPre, p)
	}
	c.Preconditions = keptPre

	var keptCases []MicroCounterexampleSpec
	for _, mc := range c.MicroCases {
		single := OperatorContract{
			Task:          c.Task,
			RunnerCmd:     c.RunnerCmd,
			Preconditions: c.Preconditions,
			MicroCases:    []MicroCounterexampleSpec{mc},
			interpreter:   c.interpreter,
		}
		rep, rerr := RunMicroCounterexamples(ctx, &single, controlPath, championPath, workDir)
		if rerr != nil {
			return pruned, changed, rerr
		}
		if !rep.Passed {
			pruned = append(pruned, "micro_case:"+mc.Name)
			changed = true
			continue
		}
		if rep.Verified() {
			verified++
		} else {
			allRan = false
		}
		keptCases = append(keptCases, mc)
	}
	c.MicroCases = keptCases
	if !allRan || verified == 0 {
		return pruned, changed, nil
	}
	c.VerifiedChampionSHAs = append(c.VerifiedChampionSHAs, champSHA)
	slices.Sort(c.VerifiedChampionSHAs)
	c.VerifiedChampionSHAs = slices.Compact(c.VerifiedChampionSHAs)
	return pruned, true, nil
}
