package search

import (
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// A Triton candidate that failed on real hardware was reported with its call stack only: the digest
// kept the first lines, and the exception is the last one.
func TestCompressDiagKeepsPythonException(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Skip(err)
	}
	defer c.Close()
	r := &optimizeRun{cfg: OptimizeConfig{Verifier: c}}
	trace := "Traceback (most recent call last):\n" + strings.Repeat("  File \"/venv/triton/runtime/jit.py\", line 733, in run\n    self.compile(src, ast=ast, target=target)\n", 40) +
		"triton.runtime.errors.MatmulError: b must be a tensor"
	if got, _ := r.compressDiag(trace); !strings.Contains(got, "MatmulError: b must be a tensor") {
		t.Fatalf("the exception is missing from the diagnostic:\n%s", got)
	}
	r.recordFailureDigest(trace)
	if !strings.Contains(r.failureDigests[0], "MatmulError") {
		t.Fatalf("the exception is missing from the failure digest:\n%s", r.failureDigests[0])
	}
}
