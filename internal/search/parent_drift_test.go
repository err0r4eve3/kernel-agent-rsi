package search

import (
	"context"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// The machine ran 10 percent slower during the second score, for the baseline and the candidate alike. A candidate
// that is 2 percent faster than its parent must not read as a regression in any comparison of the two runs.
func TestMachineDriftIsNoRegressionAgainstTheParent(t *testing.T) {
	r := negOptRun(t)
	r.cfg.Cases = []int{1, 2}
	score := func(id, parent string, base, cand map[int]float64) *candidateEval {
		var vs []verify.VerdictResult
		for _, cid := range r.cfg.Cases {
			b, c := base[cid], cand[cid]
			vs = append(vs, verify.VerdictResult{Case: cid, Verdict: "GAIN", ControlUs: &b, CandidateUs: &c})
		}
		c := &candidateEval{
			snap: loopSnapshot{iter: 1, parentID: parent, parentSource: parent},
			fam:  "tiling", id: id, src: id, path: filepath.Join(r.outDir, id+".txt"),
			outcome: &evalOutcome{}, rep: funnel.ScreenReport{StageReached: "T2", Passed: true, Verdicts: vs},
			improvedParent: true, verdict: "GAIN",
		}
		c.caseLats, c.caseVerds, c.caseBases = extractCaseMetrics(vs)
		r.recordCandidate(context.Background(), c)
		return c
	}
	score("a", "root", map[int]float64{1: 100, 2: 1000}, map[int]float64{1: 50, 2: 500})
	b := score("b", "a", map[int]float64{1: 110, 2: 1100}, map[int]float64{1: 53.9, 2: 539})

	near := func(got, want float64) bool { return math.Abs(got-want) < 1e-6 }
	if got := r.arch.byID["b"].CaseLatenciesUs; !near(got[1], 49) || !near(got[2], 490) {
		t.Fatalf("archive latencies %v are not on the baseline of the root", got)
	}
	parentLats := r.parentLatenciesLocked("a", b.caseBases)
	buckets, _, tail := ComputeBucketPerf(r.cfg.Cases, b.caseBases, parentLats, b.caseLats, nil, nil)
	if len(tail) != 0 {
		t.Errorf("tail regressions %v come from drift alone", tail)
	}
	for _, bk := range buckets {
		if !near(bk.SpeedupVsParent, 1.02) {
			t.Errorf("bucket %s: %.3fx against the parent, want 1.020x", bk.Bucket, bk.SpeedupVsParent)
		}
	}
	// Both cases beat the baseline, but the claim is about the parent.
	outcomes := []CaseOutcome{{Case: 1, Verdict: "GAIN"}, {Case: 2, Verdict: "GAIN"}}
	if wins, regs := caseChangesVsParent(outcomes, "a", parentLats, map[int]float64{1: 60, 2: 539}); wins != 1 || regs != 1 {
		t.Errorf("counted %d gains and %d regressions against the parent, want 1 and 1", wins, regs)
	}
	if wins, regs := caseChangesVsParent(outcomes, "root", nil, b.caseLats); wins != 2 || regs != 0 {
		t.Errorf("counted %d gains and %d regressions against the root, want 2 and 0", wins, regs)
	}
}

func TestSubmissionLatenciesFollowTheBaselineOfTheirRun(t *testing.T) {
	const res = `{"cases":[{"case":1,"baseline_us":110,"candidate_us":55},{"case":2,"baseline_us":220,"candidate_us":44}]}`
	got := submissionLatenciesOn(res, []int{1, 2}, map[int]float64{1: 100, 2: 200})
	if math.Abs(got[1]-50) > 1e-9 || math.Abs(got[2]-40) > 1e-9 {
		t.Fatalf("latencies %v, want 50 and 40", got)
	}
}

func TestSweepDoesNotSendTheAgentToWaitForAVoidPromotion(t *testing.T) {
	void := SubmissionReply{SubmissionView: SubmissionView{ID: "s7", State: store.SubmissionVoid, Reason: "same code as an earlier candidate apart from comments and spacing: s3"}}
	if got := sweepPromotionNextStep(void); strings.Contains(got, "campaign_result") || !strings.Contains(got, "s3") {
		t.Errorf("void promotion: %q", got)
	}
	queued := SubmissionReply{SubmissionView: SubmissionView{ID: "s8", State: store.SubmissionQueued}}
	if got := sweepPromotionNextStep(queued); !strings.Contains(got, "campaign_result with submission=s8") {
		t.Errorf("queued promotion: %q", got)
	}
}

func TestOtherVoidReasonsGetNoAdviceAboutComments(t *testing.T) {
	void := SubmissionReply{SubmissionView: SubmissionView{ID: "s7", State: store.SubmissionVoid, Reason: "stopped: the campaign's time budget ran out during this evaluation"}}
	if got := sweepPromotionNextStep(void); strings.Contains(got, "comments") || !strings.Contains(got, "time budget") {
		t.Errorf("void promotion: %q", got)
	}
}

// An archive of an older version has raw latencies. The ledger knows the baseline of each run.
func TestOldArchiveGetsTheLatenciesOfTheLedger(t *testing.T) {
	arch := NewArchive(StrategyHillClimb, 3, 1, 4)
	arch.Record(Candidate{ID: "root", Valid: true, CaseLatenciesUs: map[int]float64{1: 100}}, "root")
	arch.Record(Candidate{ID: "a", ParentID: "root", Valid: true, CaseLatenciesUs: map[int]float64{1: 55}}, "a")
	arch.Record(Candidate{ID: "a" + dropoutSuffix, ParentID: "root", Valid: true, CaseLatenciesUs: map[int]float64{1: 55}}, "a pruned")
	done := []store.Submission{{ID: "a", Purpose: "score", ResultJSON: `{"cases":[{"case":1,"baseline_us":110,"candidate_us":55}]}`}}
	for range 2 { // each evaluation opens the archive again
		rebaseArchive(arch, done, []int{1})
		if got := arch.byID["a"].CaseLatenciesUs[1]; math.Abs(got-50) > 1e-9 {
			t.Fatalf("latency %v, want 50", got)
		}
		if got := arch.byID["a"+dropoutSuffix].CaseLatenciesUs[1]; math.Abs(got-50) > 1e-9 {
			t.Fatalf("latency of the pruned variant %v, want 50", got)
		}
	}
}

// A hardware fact that is recorded during a campaign must not change how its later candidates are judged.
func TestLockedArchSpecIgnoresLaterHardwareFacts(t *testing.T) {
	ms, err := memory.Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	fp := memory.EnvFingerprint{Hardware: memory.HardwareFingerprint{Arch: "gfx1100", DeviceName: "gfx1100"}}
	record := func(v float64) {
		t.Helper()
		if _, err := ms.RecordHardwareMetric("mine", &fp, memory.HardwareMetric{Key: "topology.l2_cache_bytes", Value: v, Method: "datasheet", Status: memory.HardwareStatusVerified}); err != nil {
			t.Fatal(err)
		}
	}
	record(6 << 20)
	opt := OptimizeConfig{ArchSpec: &verify.ArchSpec{Name: "gfx1100"}, HardwareDir: t.TempDir(), MemoryStore: ms}
	if err := lockArchSpec(context.Background(), &opt, opt); err != nil {
		t.Fatal(err)
	}
	opt.archSpecLocked = true
	record(4096)
	r := &optimizeRun{cfg: opt}
	if err := r.resolveHardwareProfile(context.Background()); err != nil {
		t.Fatal(err)
	}
	if r.cfg.FlushBytes != funnel.RecommendedFlushBytes(opt.ArchSpec) {
		t.Errorf("flush of %d bytes, want that of the locked spec", r.cfg.FlushBytes)
	}
	if l2 := r.cfg.ArchSpec.L2CacheBytes; l2 == nil || *l2 != 6<<20 {
		t.Errorf("the judge uses another L2 size than at the start: %v", l2)
	}
}

// A profile that is recorded during a campaign can be the first one that matches. It must bring no new static rules.
func TestLockedCampaignKeepsItsLintPolicy(t *testing.T) {
	for name, early := range map[string]bool{"profile before the start": true, "profile after the start": false} {
		ms, err := memory.Open(t.TempDir(), nil)
		if err != nil {
			t.Fatal(err)
		}
		record := func() {
			t.Helper()
			fp := memory.EnvFingerprint{Hardware: memory.HardwareFingerprint{Arch: "gfx1100", DeviceName: "gfx1100"}}
			if _, err := ms.RecordHardwareFinding("mine", &fp, memory.HardwareFinding{Summary: "a cliff"}); err != nil {
				t.Fatal(err)
			}
		}
		cfg := OptimizeConfig{ArchSpec: &verify.ArchSpec{Name: "gfx1100"}, HardwareDir: filepath.Join("..", "..", "hardware", "profiles"), MemoryStore: ms}
		if early {
			record()
		}
		if err := lockArchSpec(context.Background(), &cfg, cfg); err != nil {
			t.Fatal(err)
		}
		if (cfg.LintPolicy != nil) != early {
			t.Errorf("%s: locked policy %+v", name, cfg.LintPolicy)
		}
		if !early {
			record()
		}
		cfg.archSpecLocked = true
		r := &optimizeRun{cfg: cfg}
		if err := r.resolveHardwareProfile(context.Background()); err != nil {
			t.Fatal(err)
		}
		if r.cfg.LintPolicy != cfg.LintPolicy {
			t.Errorf("%s: the judge uses another policy: %+v", name, r.cfg.LintPolicy)
		}
	}
}

func TestSweepPromotionStepsForEveryState(t *testing.T) {
	for state, waits := range map[string]bool{
		store.SubmissionQueued: true, store.SubmissionRunning: true,
		store.SubmissionDone: false, store.SubmissionVoid: false, store.SubmissionInfra: false,
	} {
		got := sweepPromotionNextStep(SubmissionReply{SubmissionView: SubmissionView{ID: "s1", State: state}})
		if strings.Contains(got, "Call campaign_result") != waits {
			t.Errorf("%s: %q", state, got)
		}
	}
}

// Without memory and without a hardware setting, campaign_start must not lock public limits into the contract.
func TestCampaignWithoutMemoryLocksNoPublicFacts(t *testing.T) {
	t.Setenv("KARSI_HARDWARE_DIR", filepath.Join("..", "..", "hardware", "profiles"))
	opt := OptimizeConfig{ArchSpec: &verify.ArchSpec{Name: "NVIDIA A100-SXM4-40GB"}}
	if err := lockArchSpec(context.Background(), &opt, opt); err != nil {
		t.Fatal(err)
	}
	if opt.ArchSpec.L2CacheBytes != nil || opt.LintPolicy != nil {
		t.Errorf("locked %+v with policy %+v", opt.ArchSpec, opt.LintPolicy)
	}
}

// One failed probe at the start must not lock a contract without the limits of the chip that it names.
func TestFailedProbeLocksTheLimitsOfTheNamedChip(t *testing.T) {
	t.Setenv("PATH", t.TempDir()) // no nvidia-smi
	ms, err := memory.Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	opt := OptimizeConfig{ArchSpec: &verify.ArchSpec{Name: "sm_80"}, Monitor: "nvidia-smi", MemoryStore: ms, SkipT0: true,
		HardwareDir: filepath.Join("..", "..", "hardware", "profiles")}
	if err := lockArchSpec(context.Background(), &opt, opt); err != nil {
		t.Fatal(err)
	}
	if opt.ArchSpec.Name != "sm_80" || opt.ArchSpec.L2CacheBytes == nil {
		t.Errorf("locked %+v, want the limits of the A100", opt.ArchSpec)
	}
}
