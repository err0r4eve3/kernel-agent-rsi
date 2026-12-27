package search

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

type stateCampaign struct {
	*CampaignService
	dir string
}

const stateBaseline = "static const int latency_us = 100;\n\n\n\n\nstatic const int bias = 0;\n\n\n\n\nint k(int a) { return a + latency_us + bias; }\n"

// newStateCampaign starts campaign "c" on a shell adapter. The latency is written in the source, and a source
// with "bias = 9" computes wrong results.
func newStateCampaign(t *testing.T) stateCampaign {
	t.Helper()
	dir := t.TempDir()
	dev := 2000 + int(lifecycleDevice.Add(1))
	sh := filepath.Join(dir, "harness.sh")
	mustWrite(t, sh, `#!/bin/sh
case "$1" in
compile) cp "$2" "$3" ;;
check) ! grep -q 'bias = 9' "$2" ;;
bench) sed -n 's/.*latency_us = \([0-9]*\).*/[\1.0, \1.0, \1.0, \1.0]/p' "$2" ;;
inspect) echo '{"available":true,"cases":[{"case":1,"tensors":[{"name":"x","shape":[256],"dtype":"float32","numel":256}]}]}' ;;
esac
`)
	if err := os.Chmod(sh, 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	spec, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{sh, "compile", "{source}", "{artifact}"}, CheckCmd: []string{sh, "check", "{source}"},
		BenchCmd: []string{sh, "bench", "{source}"}, InspectCmd: []string{sh, "inspect", "{cases}"},
	})
	mustWrite(t, specPath, string(spec))
	base := filepath.Join(dir, "base.c")
	mustWrite(t, base, stateBaseline)
	vc, cli := searchVerifier(t), buildCLIForSearch(t)
	c := stateCampaign{dir: dir, CampaignService: &CampaignService{
		WorkerCmd: idleWorkerCmd, Root: filepath.Join(dir, "campaigns"), FastWait: -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{AdapterSpec: specPath, Optimize: OptimizeConfig{
				ControlPath: a.Baseline, Cases: []int{1}, TimingMode: "warm", PairedProcs: 3, PairedSamples: 2, SkipT0: true,
				DeviceIndices: []int{dev}, ArchSpec: &verify.ArchSpec{Name: "gfx1100"}, MemoryRoot: "none",
			}}, []string{sh, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter, cfg.Verifier = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}, vc
			return cfg, func() {}, nil
		},
	}}
	if _, err := c.Start(t.Context(), tools.CampaignStartArgs{Campaign: "c", Baseline: base}); err != nil {
		t.Fatal(err)
	}
	return c
}

func (c stateCampaign) submit(t *testing.T, family string, us, bias int) string {
	t.Helper()
	p := filepath.Join(c.dir, fmt.Sprintf("%s-%d-%d.c", family, us, bias))
	mustWrite(t, p, strings.NewReplacer("latency_us = 100", fmt.Sprint("latency_us = ", us), "bias = 0", fmt.Sprint("bias = ", bias)).Replace(stateBaseline))
	zero := 0
	raw, err := c.Submit(t.Context(), tools.CampaignSubmitArgs{Campaign: "c", Path: p, Parent: "root", Purpose: "score", Family: family, WaitSeconds: &zero})
	if err != nil {
		t.Fatal(err)
	}
	return raw.(SubmissionReply).ID
}

// evalTo judges the next submission and settles it with the given state, as a worker that dies before
// OnAccepted would leave it.
func (c stateCampaign) evalTo(t *testing.T, state string) {
	t.Helper()
	ctx := t.Context()
	o, done, err := c.open(ctx, "c")
	if err != nil {
		t.Fatal(err)
	}
	defer done()
	cfg, closeAll, err := c.Connect(o.spec)
	if err != nil {
		t.Fatal(err)
	}
	defer closeAll()
	cfg = campaignRunConfig(cfg, o.Ledger, o.contract.BaselineSHA256)
	sub, ok, err := o.DB.ClaimNextSubmission(ctx, "c", "w")
	if err != nil || !ok {
		t.Fatalf("no submission to judge: %v", err)
	}
	ev, err := evalSubmission(ctx, cfg, sub, o.SourcePath(sub.SourceSHA256, sub.SourceExt))
	if err != nil {
		t.Fatal(err)
	}
	if ev.State = state; state != store.SubmissionDone {
		ev.Reason = "the seal check failed"
	}
	if _, err := o.DB.FinishSubmission(ctx, sub.ID, ev.SubmissionOutcome); err != nil {
		t.Fatal(err)
	}
}

func (c stateCampaign) reopen(t *testing.T) *optimizeRun {
	t.Helper()
	o, done, err := c.open(t.Context(), "c")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(done)
	r, closeAll, err := c.run(t.Context(), o)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(closeAll)
	return r
}

func TestSearchStateFollowsTheLedger(t *testing.T) {
	t.Parallel()
	c := newStateCampaign(t)

	void := c.submit(t, "voided", 50, 0)
	c.evalTo(t, store.SubmissionVoid)
	r := c.reopen(t)
	if r.arch.byID[void] != nil || r.bandit.Stats["voided"] != nil || r.lh.pop.Best() != nil {
		t.Errorf("a void submission left a trace: node=%v bandit=%+v best=%v", r.arch.byID[void], r.bandit.Stats["voided"], r.lh.pop.Best())
	}

	kept := c.submit(t, "kept", 60, 0)
	c.evalTo(t, store.SubmissionDone)
	r = c.reopen(t)
	if n := r.arch.byID[kept]; n == nil || !n.Valid || r.bandit.Stats["kept"] == nil {
		t.Fatalf("an accepted submission was lost: node=%+v bandit=%+v", n, r.bandit.Stats["kept"])
	}
	if b := r.lh.pop.Best(); b == nil || b.ID != kept || len(r.lh.grid.Elites()) != 1 {
		t.Errorf("a new process does not know the elite %s: best=%+v elites=%d", kept, b, len(r.lh.grid.Elites()))
	}
	if target, _ := r.arch.confirmTarget(); target == nil || target.ID != kept {
		t.Errorf("the re-test would take %+v, not %s", target, kept)
	}

	// An accepted submission needs its state, so a failed write must not end in a verdict.
	unsaved := c.submit(t, "unsaved", 40, 0)
	sub, err := r.cfg.Store.GetSubmission(t.Context(), unsaved)
	if err != nil {
		t.Fatal(err)
	}
	r.holdLessons = true
	if err := os.MkdirAll(filepath.Join(pendingStatePath(r.archPath), "in the way"), 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(filepath.Dir(r.cfg.ControlPath), sub.SourceSHA256+sub.SourceExt)
	if out, err := r.judgeSubmission(t.Context(), sub, path); !errors.Is(err, adapter.ErrInfra) {
		t.Fatalf("a failed state write must fail as infrastructure, got %+v err=%v", out, err)
	}
}

func TestFaultIsolationSpendsOneBudget(t *testing.T) {
	t.Parallel()
	c := newStateCampaign(t)
	id := c.submit(t, "wrong", 70, 9)
	if err := c.Worker(t.Context(), "c", "w"); err != nil {
		t.Fatal(err)
	}
	files, err := filepath.Glob(filepath.Join(c.Root, "c", "eval", "isolate-"+id, "subset*"))
	if err != nil || len(files) == 0 {
		t.Fatalf("the failure was not isolated: %v", err)
	}
	whole := 0
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(b), "latency_us = 70") && strings.Contains(string(b), "bias = 9") {
			whole++
		}
	}
	if whole != 1 {
		t.Errorf("the whole edit was repeated %d times: isolation ran more than once (%d checks)", whole, len(files))
	}
}

// The plateau must build up over submissions that are judged in separate processes.
func TestPlateauSurvivesANewProcess(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	arch := NewArchive(StrategyHillClimb, 3, 2, 4)
	arch.Record(Candidate{ID: "root", Valid: true}, "root")
	one := newLongHorizonEngine(ctx, nil, "", "", 2)
	var sum OptimizeSummary
	path := filepath.Join(t.TempDir(), "state.json")
	for i := range 6 {
		cand := Candidate{ID: fmt.Sprint("s", i), ParentID: "root", Family: "tiling", Valid: i == 0, SpeedupPct: 10 - 5*float64(i), Verdict: "REGRESSION"}
		arch.Record(cand, cand.ID)
		one.Observe(ctx, cand, "", cand.ID, "", nil, &sum)
		if err := arch.Save(path); err != nil {
			t.Fatal(err)
		}
		loaded, err := LoadArchive(path)
		if err != nil {
			t.Fatal(err)
		}
		other := newLongHorizonEngine(ctx, nil, "", "", 2)
		other.replay(loaded)
		if got, want := other.pop.CascadeTier(), one.pop.CascadeTier(); got != want {
			t.Fatalf("after %d candidates: a new process is at %q, the same process at %q", i+1, got, want)
		}
	}
	if one.pop.CascadeTier() != "strong" {
		t.Fatal("the fixture never reached the plateau")
	}
}

func TestOnlyASupportedClaimBecomesSharedExperience(t *testing.T) {
	t.Parallel()
	for _, tampered := range []bool{false, true} {
		t.Run(fmt.Sprint("tampered=", tampered), func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			c := newStateCampaign(t)
			id := c.submit(t, "tiling", 60, 0)
			if err := c.Worker(ctx, "c", "w1"); err != nil {
				t.Fatal(err)
			}
			c.MaxWait = 10 * time.Millisecond
			if _, err := c.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c"}); err != nil {
				t.Fatal(err)
			}
			if err := c.Worker(ctx, "c", "w2"); err != nil {
				t.Fatal(err)
			}
			gains := func() int {
				db, err := store.Open(store.CampaignsDBPath(c.Root))
				if err != nil {
					t.Fatal(err)
				}
				defer db.Close()
				pairs, err := db.QuerySlowFastPairs(ctx, "", "", "", 10)
				if err != nil {
					t.Fatal(err)
				}
				edges, err := db.QueryExperienceEdges(ctx, "", "", "gain", 10)
				if err != nil {
					t.Fatal(err)
				}
				return len(pairs) + len(edges)
			}
			if n := gains(); n != 0 {
				t.Errorf("%d gains were shared before the campaign closed", n)
			}
			if tampered {
				matches, _ := filepath.Glob(filepath.Join(c.Root, "c", "eval", "confirm-*", "paired.json"))
				if len(matches) == 0 {
					t.Fatal("no re-test samples")
				}
				for _, p := range matches {
					b, err := os.ReadFile(p)
					if err != nil {
						t.Fatal(err)
					}
					mustWrite(t, p, strings.ReplaceAll(string(b), `"correct": true`, `"correct": false`))
				}
			}
			c.MaxWait = 5 * time.Second
			raw, err := c.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c"})
			if err != nil {
				t.Fatal(err)
			}
			rep := raw.(CampaignReport)
			want := map[bool]string{false: "CONFIRMED", true: "NOT_SUPPORTED"}[tampered]
			if rep.Champion == nil || rep.Champion.Verdict != want {
				t.Fatalf("champion %+v (%s), want %s", rep.Champion, rep.Conclusion, want)
			}
			n := gains()
			if (n > 0) == tampered {
				t.Errorf("tampered=%v left %d shared gains of %s", tampered, n, id)
			}
			// A process that stopped right after closing had learned nothing yet. The next call catches up.
			db, err := store.Open(store.CampaignsDBPath(c.Root))
			if err != nil {
				t.Fatal(err)
			}
			for _, table := range []string{"experience_provenance", "slow_fast_pairs", "experience_edges", "playbook_bullets"} {
				if _, err := db.Raw().ExecContext(ctx, "DELETE FROM "+table); err != nil {
					t.Fatal(err)
				}
			}
			_ = db.Close()
			for i, want := range []int{0, n} { // the first call finds the marker of the finished run
				if _, err := c.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c"}); err != nil {
					t.Fatal(err)
				}
				if got := gains(); got != want {
					t.Errorf("call %d after closing: %d shared gains, want %d", i, got, want)
				}
				_ = os.Remove(filepath.Join(c.Root, "c", closeEpochMarker))
			}
		})
	}
}
