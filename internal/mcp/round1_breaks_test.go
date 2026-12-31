package mcp

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

type staticScopeOps struct {
	tools.CampaignOps
	sc tools.CampaignScope
}

func (s staticScopeOps) ActiveScope(_ any, _ string) (tools.CampaignScope, error) {
	return s.sc, nil
}

func TestInlineSourceWinsOverUncreatedPathAndOutlinesPython(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	srv := &Server{Roots: []string{root}}

	var lines []string
	lines = append(lines, "import torch", "import triton", "import triton.language as tl", "", "@triton.jit", "def _kern(ptr, N: tl.constexpr):")
	for i := 0; i < 130; i++ {
		lines = append(lines, "    x = tl.load(ptr)")
	}
	lines = append(lines, "def run(x):", "    return x")
	pySrc := strings.Join(lines, "\n")

	// 1. read_hashlines without path on >120-line inline Python source must outline Python symbols (not kernel.cu).
	rawArgs, _ := json.Marshal(map[string]any{"source": pySrc})
	resp := srv.toolShared("read_hashlines", rawArgs)
	if isErr, _ := resp["isError"].(bool); isErr {
		t.Fatalf("read_hashlines inline failed: %+v", resp)
	}
	content := resp["content"].([]map[string]any)[0]["text"].(string)
	if !strings.Contains(content, `"_kern"`) || !strings.Contains(content, `"run"`) {
		t.Fatalf("expected Python symbols _kern and run in oversized inline outline, got: %s", content)
	}

	// 2. read_hashlines with inline source AND a not-yet-created or virtual path hint must succeed ("source wins over path").
	rawArgsWithVirtualPath, _ := json.Marshal(map[string]any{
		"source":     "def run(x):\n    return x + 1\n",
		"path":       filepath.Join(root, "does_not_exist_yet.py"),
		"start_line": 1,
		"end_line":   5,
	})
	resp2 := srv.toolShared("read_hashlines", rawArgsWithVirtualPath)
	if isErr, _ := resp2["isError"].(bool); isErr {
		t.Fatalf("expected inline source to win over uncreated path, got: %+v", resp2)
	}

	// 3. lint_and_check_patch with SkipT0=true scope and LockKernelSignatures=true enforces signature lock while skipping protected-pattern T0 rejection.
	parent := "__global__ void compute(int* x) {\n    x[0] += 1;\n}\n"
	resSkip := tools.LintAndCheckPatch(nil, tools.LintPatchRequest{
		ParentSource:         parent,
		FilePath:             "kern.cu",
		CandidateSource:      "__global__ void compute(int* x) {\n    float atol = 1e-3f;\n    x[0] += int(atol);\n}\n",
		AllowWholeFile:       true,
		SkipT0:               true,
		LockKernelSignatures: true,
	})
	if !resSkip.OK {
		t.Fatalf("expected SkipT0=true to allow protected token without verifier rejection, got: %+v", resSkip)
	}
	resSigLock := tools.LintAndCheckPatch(nil, tools.LintPatchRequest{
		ParentSource:         parent,
		FilePath:             "kern.cu",
		CandidateSource:      "__global__ void compute_renamed(int* x) {\n    x[0] += 1;\n}\n",
		AllowWholeFile:       true,
		SkipT0:               true,
		LockKernelSignatures: true,
	})
	if resSigLock.OK || resSigLock.ProtectedOK {
		t.Fatalf("expected LockKernelSignatures=true to reject signature rename in LintAndCheckPatch, got: %+v", resSigLock)
	}
}
