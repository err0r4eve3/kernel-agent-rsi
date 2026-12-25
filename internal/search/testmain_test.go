package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

var searchTestDir string
var lifecycleDevice atomic.Int32

// idleWorkerCmd stands in for the worker process in tests that evaluate with svc.Worker in this process.
// It must stay alive: the ledger gives up on a submission after three workers that ended without claiming
// it, so with a command like "true" a slow machine settles the submission before the test evaluates it.
var idleWorkerCmd = []string{"/bin/sh", "-c", "sleep 20"}

func TestMain(m *testing.M) {
	infraRetryDelays = []time.Duration{10 * time.Millisecond, 50 * time.Millisecond}
	dir, err := os.MkdirTemp("", "karsi-search-test-*")
	if err != nil {
		panic(err)
	}
	searchTestDir = dir
	_ = os.Setenv("KARSI_GPU_LOCK_DIR", filepath.Join(dir, "locks"))
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

func mustWrite(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func (r *optimizeRun) toolQuickEval(ctx context.Context, src string, cases []int) (any, error) {
	if r.cfg.T1Resident == nil && r.cfg.Adapter == nil {
		return map[string]any{"passed": false, "error": "no GPU adapter configured"}, nil
	}
	if len(cases) == 0 {
		cases = r.cfg.Cases
	}
	if rejected := r.rejectDraft(src); rejected != nil {
		return rejected, nil
	}
	lctx, unlock, lerr := adapter.LockDevice(ctx, r.defaultDev)
	if lerr != nil {
		return nil, lerr
	}
	defer unlock()
	p, err := r.writeToolDraft(src)
	if err != nil {
		return nil, err
	}
	rep, err := r.measureDraft(lctx, p, src, cases)
	if err != nil {
		return map[string]any{"passed": false, "all_cases": false, "error": clipMiddle(err.Error(), 2000)}, nil
	}
	return rep, nil
}

const wideParent = "l1\nalpha=0\nl2\nbeta=0\nl3\ngamma=0\nl4\ndelta=0\nl5\n"
const lifecycleCtrl = "#define A 40\n#define B 40\n#define C 20\nint k(){return A+B+C;}\n"

func shellAdapter(t *testing.T, dir, compile, check, bench string) *adapter.Runner {
	t.Helper()
	sh := func(body string) []string {
		return []string{"/bin/sh", "-c", body, "sh", "{source}", "{artifact}"}
	}
	spec := adapter.CmdAdapterSpec{CompileCmd: sh(compile), BenchCmd: sh(bench), StructuredErrors: true, TimeoutSec: 20}
	if check != "" {
		spec.CheckCmd = sh(check)
	}
	raw, _ := json.Marshal(spec)
	path := filepath.Join(dir, "spec.json")
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return &adapter.Runner{BridgeCmd: []string{buildCLIForSearch(t), "adapter-cmd", "--spec", path}}
}

func benchUs(cond string) string {
	return cond + ` printf '{"samples_us":[%s.0,%s.1,%s.2,%s.0],"pre_call_flushes":4}\n' $us $us $us $us`
}

func searchVerifier(t *testing.T) *verify.Client {
	t.Helper()
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}
