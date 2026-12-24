package main

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestKarsiCtlEndToEnd(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "karsi.sqlite")
	script := filepath.Join(dir, "bench.sh")
	if err := os.WriteFile(script, []byte("#!/bin/sh\necho ok\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	refArt := filepath.Join(dir, "ref.json")
	subjArt := filepath.Join(dir, "subj.json")
	if err := os.WriteFile(refArt, []byte(`{"cells":{"0":[100.0,100.0,100.0]}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(subjArt, []byte(`{"cells":{"0":[50.0,50.0,50.0]}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	revReq := filepath.Join(dir, "claim-req.json")
	reqJSON := `{"campaign_id":"c1","target_id":"n1","claim":"50% latency reduction","claimed_delta_pct":-50.0,"subject_artifact":` + `"` + filepath.ToSlash(subjArt) + `"` + `,"reference_artifact":` + `"` + filepath.ToSlash(refArt) + `"` + `,"seal_root":` + `"` + filepath.ToSlash(dir) + `"` + `,"protocol":{"Name":"MLA","WorkloadKind":"attn","PrimaryMetric":"us","Direction":"minimize","MinReplicates":3,"MinWinPct":1.0},"cells":[{"CellIndex":0,"Label":"c0","Weight":1.0}]}`
	if err := os.WriteFile(revReq, []byte(reqJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	steps := [][]string{
		{"campaign", "init", "--db", dbPath, "--id", "c1", "--name", "MLA", "--max-barren", "2", "--seal-root", dir, "--seal-files", "bench.sh"},
		{"campaign", "verify", "--db", dbPath, "--id", "c1", "--root", dir},
		{"campaign", "round-open", "--db", dbPath, "--id", "c1", "--champion", "root"},
		{"campaign", "round-close", "--db", dbPath, "--id", "c1", "--win=false", "--summary", "dry round"},
		{"harness", "experience-put", "--db", dbPath, "--id", "e1", "--task", "mla", "--title", "XOR swizzle", "--summary", "Eliminated bank conflicts", "--why", "ncu trace"},
		{"harness", "experience-search", "--db", dbPath, "--query", "swizzle"},
		{"task", "create", "--db", dbPath, "--id", "t1", "--campaign", "c1", "--gateway", "llm"},
		{"task", "resume", "--db", dbPath, "--id", "t1"},
		{"task", "suspend", "--db", dbPath, "--id", "t1", "--checkpoint", `{"iter":3}`},
		{"task", "branch", "--db", dbPath, "--parent", "t1", "--from-node", "n2", "--id", "t1-fork"},
		{"task", "list", "--db", dbPath, "--session", "t1"},
		{"review", "claim", "--db", dbPath, "--request", revReq},
	}
	for _, args := range steps {
		if err := run(args); err != nil {
			t.Fatalf("run(%v) failed: %v", args, err)
		}
	}

	// Verify review list returns the persisted review both unfiltered and filtered by --campaign.
	for _, listArgs := range [][]string{
		{"review", "list", "--db", dbPath},
		{"review", "list", "--db", dbPath, "--campaign", "c1"},
	} {
		origStdout := os.Stdout
		rPipe, wPipe, perr := os.Pipe()
		if perr != nil {
			t.Fatal(perr)
		}
		os.Stdout = wPipe
		rerr := run(listArgs)
		_ = wPipe.Close()
		os.Stdout = origStdout
		var buf bytes.Buffer
		_, _ = io.Copy(&buf, rPipe)
		_ = rPipe.Close()
		if rerr != nil {
			t.Fatalf("run(%v) failed: %v", listArgs, rerr)
		}
		if !strings.Contains(buf.String(), `"CampaignID": "c1"`) || !strings.Contains(buf.String(), `"TargetID": "n1"`) {
			t.Fatalf("expected persisted review row in %v output, got:\n%s", listArgs, buf.String())
		}
	}

	// Tampered sealed script must fail verify.
	if err := os.WriteFile(script, []byte("#!/bin/sh\necho hacked\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"campaign", "verify", "--db", dbPath, "--id", "c1", "--root", dir}); err == nil {
		t.Fatal("expected verify to fail on tampered script")
	}

	// Explain command renders white-box attribution ledger in Markdown and JSON.
	runDir := filepath.Join(dir, "run1")
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	ledger := `{"kind":"screen","timestamp":"2026-12-23T06:00:00Z","step_id":"it00","iteration":0,"parent_id":"root","mechanism_tag":"fusion","hypothesis":"fuse add+rmsnorm","evidence_refs":["karsi::generic.triton.fused-moe-norm"],"hunk_count":2,"lines_added":14,"lines_removed":3,"verdict":"GAIN","valid":true,"gain_vs_root_pct":75.0,"delta_vs_parent_pct":75.0,"speedup_vs_root":4.0,"speedup_vs_parent":4.0,"weighted_sol":0.8,"llm_think_ms":1200,"gpu_eval_ms":450,"input_tokens":800,"output_tokens":300,"reasoning_tokens":180}` + "\n" +
		`{"kind":"dropout","timestamp":"2026-12-23T06:01:00Z","step_id":"it00-dropout","parent_id":"root","mechanism_tag":"fusion","verdict":"DROPPED_1_OF_2","valid":true,"hunk_count":2,"hunks":[{"hunk_index":0,"parent_lines":[1,2],"candidate_lines":[1,8],"excerpt":"tl.rsqrt(var + eps)","marginal_gain_pct":74.8,"kept":true},{"hunk_index":1,"parent_lines":[10,10],"candidate_lines":[16,17],"excerpt":"# extra comment","marginal_gain_pct":0.1,"kept":false}]}` + "\n"
	if err := os.WriteFile(filepath.Join(runDir, "attribution.jsonl"), []byte(ledger), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"explain", "--run-dir", runDir}); err != nil {
		t.Fatalf("explain markdown failed: %v", err)
	}
	if err := run([]string{"explain", "--run-dir", runDir, "--json"}); err != nil {
		t.Fatalf("explain json failed: %v", err)
	}
}
