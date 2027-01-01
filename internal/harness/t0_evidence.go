package harness

import (
	"cmp"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// KnownKernel is a row of testdata/verifier_champions: a kernel that ran on a GPU, and what T0 must say about it.
type KnownKernel struct {
	ID       string  `json:"id"`
	Operator string  `json:"operator"`
	Arch     string  `json:"arch"`
	Verdict  string  `json:"verdict"`
	Speedup  float64 `json:"speedup"`
	// Control is the baseline of the campaign, for an operator whose baseline tells T0 something (see
	// PolicyWithControlContext).
	Control string `json:"control"`
	// Errors maps each T0 error that is right (see T0ErrorKey) to its reason. T0 must report these and no others.
	Errors map[string]string `json:"errors"`
	Source string            `json:"source"`
}

// errNoKnownKernels says that this host has no such corpus, for example because the program runs outside of the repository.
var errNoKnownKernels = errors.New("no kernels with known GPU results (testdata/verifier_champions) on this host")

// loadKnownKernels reads the corpus once for the process.
var loadKnownKernels = sync.OnceValues(func() ([]KnownKernel, error) {
	path := locateTestdata(filepath.Join("verifier_champions", "kernels.jsonl"))
	if path == "" {
		return nil, errNoKnownKernels
	}
	return proc.ReadJSONL[KnownKernel](path)
})

// T0ErrorKey names a T0 error without its details: the rule and the head of its message.
func T0ErrorKey(d verify.LintDiagnostic) string {
	head, _, _ := strings.Cut(d.Message, ":")
	return d.RuleID + " " + strings.TrimSpace(head)
}

func t0ErrorKeys(diags []verify.LintDiagnostic) []string {
	var keys []string
	for _, d := range diags {
		if strings.EqualFold(d.Severity, "error") {
			keys = append(keys, T0ErrorKey(d))
		}
	}
	slices.Sort(keys)
	return slices.Compact(keys)
}

// t0Setting returns the policy and the chip facts that a campaign on arch uses when it names no policy.
func t0Setting(hardwareDir, arch string) (*verify.PreflightPolicy, *verify.ArchSpec, error) {
	pub := memory.DiscoverPublicHardwareDir(hardwareDir)
	pol, _, err := memory.LoadHardwareLintPolicy(pub, arch)
	if err != nil {
		return nil, nil, err
	}
	spec := &verify.ArchSpec{Name: arch}
	var public *memory.Store
	prof, ok, err := public.MatchHardwareProfile(memory.EnvFingerprint{Hardware: memory.HardwareFingerprint{Arch: arch}}, pub)
	if err != nil {
		return nil, nil, err
	}
	if ok {
		spec = prof.MergeArchSpec(spec)
	}
	return pol, spec, nil
}

// checkNewRulesAgainstKnownKernels returns the faster kernels that a new rule would reject.
func checkNewRulesAgainstKnownKernels(rules, live []VerifierRule) ([]string, error) {
	fresh := slices.DeleteFunc(slices.Clone(rules), func(r VerifierRule) bool { return isLiveRule(r, live) })
	if len(fresh) == 0 {
		return nil, nil
	}
	kernels, err := loadKnownKernels()
	if err != nil {
		return nil, err
	}
	var hits []string
	for _, k := range kernels {
		if verify.OutcomeOf(k.Verdict, "") == verify.OutcomeFaster && hasErrorDiag(CheckVerifierRules(k.Source, ruleTargetOfArch(k.Arch), fresh)) {
			hits = append(hits, "champion:"+k.ID)
		}
	}
	return hits, nil
}

// T0Audit compares today's T0 with the kernels of a dataset that ran correctly and faster on a GPU.
type T0Audit struct {
	FasterKernels int `json:"faster_kernels"`
	// Explained counts the kernels that T0 rejects only for reasons that testdata/verifier_champions gives.
	Explained int           `json:"explained_rejections"`
	Rejected  []T0Rejection `json:"unexplained_rejections"`
}

// T0Rejection is a kernel that a GPU proved right and that T0 rejects.
type T0Rejection struct {
	StepID   string   `json:"step_id"`
	Operator string   `json:"operator"`
	Arch     string   `json:"arch"`
	Speedup  float64  `json:"speedup"`
	Errors   []string `json:"errors"`
}

// AuditT0 lints every kernel of the dataset that beat its baseline on a GPU. A rule that rejects such a kernel is
// wrong, or the kernel has a defect that its cases do not reach.
func AuditT0(client *verify.Client, datasetDir, hardwareDir string) (T0Audit, error) {
	audit := T0Audit{Rejected: []T0Rejection{}}
	known, err := loadKnownKernels()
	if err != nil && !errors.Is(err, errNoKnownKernels) {
		return audit, err
	}
	explained := make(map[string]bool)
	for _, k := range known {
		for e := range k.Errors {
			explained[k.Operator+" "+k.Arch+" "+e] = true
		}
	}
	for _, vis := range []string{datarsi.VisibilityPublic, datarsi.VisibilityPrivate} {
		runs, err := datarsi.ReadCorpusRuns(datasetDir, vis)
		if err != nil {
			return audit, err
		}
		steps, err := datarsi.ReadCorpusSteps(datasetDir, vis)
		if err != nil {
			return audit, err
		}
		baselines := make(map[string]string, len(runs))
		for _, r := range runs {
			baselines[r.RunID] = r.BaselineSHA256
		}
		blobs := make(map[string]string)
		best := make(map[string]datarsi.CorpusStep)
		for _, s := range steps {
			blobs[s.ParentSHA256], blobs[s.SourceSHA256] = s.ParentBlobRelPath, s.BlobRelPath
			key := s.ArchTag + " " + s.SourceSHA256
			if old, seen := best[key]; s.BlobRelPath != "" && verify.OutcomeOf(s.Verdict, "") == verify.OutcomeFaster &&
				(!seen || s.SpeedupVsBase > old.SpeedupVsBase) {
				best[key] = s
			}
		}
		for _, s := range best {
			src, err := datarsi.ReadCorpusBlob(datasetDir, vis, s.BlobRelPath, s.SourceSHA256)
			if err != nil {
				return audit, fmt.Errorf("step %s: %w", s.StepID, err)
			}
			var control []byte
			if base := baselines[s.RunID]; blobs[base] != "" {
				if control, err = datarsi.ReadCorpusBlob(datasetDir, vis, blobs[base], base); err != nil {
					return audit, fmt.Errorf("baseline of step %s: %w", s.StepID, err)
				}
			}
			pol, spec, err := t0Setting(hardwareDir, s.ArchTag)
			if err != nil {
				return audit, err
			}
			rep, err := LintKernelWithRules(client, string(src), PolicyWithControlContext(pol, "", control), spec, nil)
			if err != nil {
				return audit, err
			}
			audit.FasterKernels++
			found := t0ErrorKeys(rep.Diagnostics)
			open := slices.DeleteFunc(slices.Clone(found), func(e string) bool { return explained[s.OperatorID+" "+s.ArchTag+" "+e] })
			switch {
			case len(open) > 0:
				audit.Rejected = append(audit.Rejected, T0Rejection{StepID: s.StepID, Operator: s.OperatorID, Arch: s.ArchTag, Speedup: s.SpeedupVsBase, Errors: open})
			case len(found) > 0:
				audit.Explained++
			}
		}
	}
	slices.SortFunc(audit.Rejected, func(a, b T0Rejection) int {
		return cmp.Or(-cmp.Compare(a.Speedup, b.Speedup), cmp.Compare(a.StepID, b.StepID))
	})
	return audit, nil
}

// locateTestdata finds a file or folder of the repository's testdata from the working directory upwards, then from the
// program upwards: most campaigns run in the folder of another project.
func locateTestdata(rel string) string {
	var starts []string
	if dir, err := os.Getwd(); err == nil {
		starts = append(starts, dir)
	}
	if exe, err := os.Executable(); err == nil {
		if real, err := filepath.EvalSymlinks(exe); err == nil {
			starts = append(starts, filepath.Dir(real))
		}
	}
	for _, dir := range starts {
		for range 6 {
			path := filepath.Join(dir, "testdata", rel)
			if _, err := os.Stat(path); err == nil {
				return path
			}
			dir = filepath.Dir(dir)
		}
	}
	return ""
}
