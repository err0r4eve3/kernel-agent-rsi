package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestUnifiedTopBoardGCReviewHarnessAndExplain(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	dbPath := filepath.Join(root, "campaigns.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	if err := db.EnsureCampaign(ctx, "rope-r3", "RoPE R3"); err != nil {
		t.Fatal(err)
	}
	maxSubs := int64(8)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "rope-r3",
		BaselineSHA256: "b001",
		MaxSubmissions: &maxSubs,
		StartedAt:      "2026-12-24T08:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	res, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "rope-s1", CampaignID: "rope-r3", DedupKey: "d1", Purpose: "score", SourceSHA256: "s001",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok, err := db.ClaimNextSubmission(ctx, "rope-r3", "w1"); err != nil || !ok {
		t.Fatalf("claim: ok=%v err=%v", ok, err)
	}
	if _, err := db.FinishSubmission(ctx, res.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  12400,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"geomean_speedup":3.250,"gain_vs_baseline_pct":69.23,"cases":[{"case":1,"verdict":"GAIN","baseline_us":325,"candidate_us":100}]}`,
	}); err != nil {
		t.Fatal(err)
	}

	if err := db.EnsureCampaign(ctx, "camp-closed", "camp-closed"); err != nil {
		t.Fatal(err)
	}
	reason := "finished"
	if err := db.UpdateCampaignProgress(ctx, "camp-closed", nil, 0, "closed", &reason); err != nil {
		t.Fatal(err)
	}
	script := filepath.Join(root, "bench.sh")
	_ = os.WriteFile(script, []byte("#!/bin/sh\necho ok\n"), 0o755)
	if _, err := db.RecordSealedManifest(ctx, "camp-closed", root, []string{"bench.sh"}); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	// 1. Boxed TUI, Table, JSON, and top/board dispatch
	var tuiBuf bytes.Buffer
	if err := runTop(ctx, TopOptions{
		DBInput:   root,
		Width:     104,
		NoColor:   true,
		Out:       &tuiBuf,
		IsTTYFunc: func() bool { return false },
	}); err != nil {
		t.Fatalf("runTop TUI: %v", err)
	}
	for _, want := range []string{"KARSI TOP", "rope-r3", "3.250x", "[RUN ]", "* CHAMP"} {
		if !strings.Contains(tuiBuf.String(), want) {
			t.Fatalf("TUI output missing %q:\n%s", want, tuiBuf.String())
		}
	}
	var jsonBuf bytes.Buffer
	if err := runTop(ctx, TopOptions{DBInput: dbPath, AsJSON: true, Out: &jsonBuf}); err != nil {
		t.Fatalf("runTop JSON: %v", err)
	}
	var suite datarsi.BoardSuite
	if err := json.Unmarshal(jsonBuf.Bytes(), &suite); err != nil || suite.Rollup.TotalCampaigns < 1 {
		t.Fatalf("unexpected JSON suite: %+v err=%v", suite, err)
	}
	if err := dispatch([]string{"top", "--db", dbPath, "--table", "--no-color"}); err != nil {
		t.Fatalf("dispatch top: %v", err)
	}

	// 2. GC closed campaign scratch while preserving recording.jsonl and active campaigns
	closedEval := filepath.Join(root, "camp-closed", "eval")
	activeEval := filepath.Join(root, "rope-r3", "eval")
	_ = os.MkdirAll(filepath.Join(closedEval, "isolate-s1"), 0o755)
	_ = os.MkdirAll(filepath.Join(activeEval, "isolate-s2"), 0o755)
	_ = os.WriteFile(filepath.Join(closedEval, "isolate-s1", "subset.bin"), []byte("scratch"), 0o644)
	_ = os.WriteFile(filepath.Join(closedEval, "recording.jsonl"), []byte(`{"case":1}`+"\n"), 0o644)
	_ = os.WriteFile(filepath.Join(activeEval, "isolate-s2", "subset.bin"), []byte("active"), 0o644)
	if err := dispatch([]string{"gc", "--root", root, "--retention-days", "0"}); err != nil {
		t.Fatalf("dispatch gc: %v", err)
	}
	if _, err := os.Stat(filepath.Join(closedEval, "isolate-s1")); !os.IsNotExist(err) {
		t.Fatalf("expected closed scratch removed, err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(closedEval, "recording.jsonl")); err != nil {
		t.Fatalf("expected recording.jsonl preserved: %v", err)
	}
	if _, err := os.Stat(filepath.Join(activeEval, "isolate-s2", "subset.bin")); err != nil {
		t.Fatalf("expected active eval untouched: %v", err)
	}

	// 3. Harness experience, Review claim/list, and Explain
	if err := dispatch([]string{"harness", "experience-put", "--db", dbPath, "--id", "e1", "--task", "mla", "--title", "XOR swizzle", "--summary", "Eliminated bank conflicts", "--why", "ncu trace"}); err != nil {
		t.Fatalf("harness experience-put: %v", err)
	}
	if err := dispatch([]string{"harness", "experience-search", "--db", dbPath, "--query", "swizzle"}); err != nil {
		t.Fatalf("harness experience-search: %v", err)
	}
	refArt := filepath.Join(root, "ref.json")
	subjArt := filepath.Join(root, "subj.json")
	_ = os.WriteFile(refArt, []byte(`{"cells":{"0":[100.0,100.0,100.0]}}`), 0o644)
	_ = os.WriteFile(subjArt, []byte(`{"cells":{"0":[50.0,50.0,50.0]}}`), 0o644)
	revReq := filepath.Join(root, "claim-req.json")
	reqJSON := `{"campaign_id":"camp-closed","target_id":"n1","claim":"50% latency reduction","claimed_delta_pct":50.0,"subject_artifact":` + `"` + filepath.ToSlash(subjArt) + `"` + `,"reference_artifact":` + `"` + filepath.ToSlash(refArt) + `"` + `,"seal_root":` + `"` + filepath.ToSlash(root) + `"` + `,"protocol":{"Name":"MLA","WorkloadKind":"attn","PrimaryMetric":"us","Direction":"minimize","MinReplicates":3,"MinWinPct":1.0},"cells":[{"CellIndex":0,"Label":"c0","Weight":1.0}]}`
	_ = os.WriteFile(revReq, []byte(reqJSON), 0o644)
	if err := dispatch([]string{"review", "claim", "--db", dbPath, "--request", revReq}); err != nil {
		t.Fatalf("review claim: %v", err)
	}
	origStdout := os.Stdout
	rPipe, wPipe, _ := os.Pipe()
	os.Stdout = wPipe
	rerr := dispatch([]string{"review", "list", "--db", dbPath, "--campaign", "camp-closed"})
	_ = wPipe.Close()
	os.Stdout = origStdout
	var buf bytes.Buffer
	_, _ = io.Copy(&buf, rPipe)
	_ = rPipe.Close()
	if rerr != nil || !strings.Contains(buf.String(), `"CampaignID": "camp-closed"`) {
		t.Fatalf("review list failed: err=%v out=%s", rerr, buf.String())
	}

	runDir := filepath.Join(root, "run1")
	_ = os.MkdirAll(runDir, 0o755)
	ledger := `{"kind":"screen","timestamp":"2026-12-23T06:00:00Z","step_id":"it00","iteration":0,"parent_id":"root","mechanism_tag":"fusion","hypothesis":"fuse add+rmsnorm","hunk_count":1,"lines_added":8,"lines_removed":2,"verdict":"GAIN","valid":true,"gain_vs_root_pct":75.0,"delta_vs_parent_pct":75.0,"speedup_vs_root":4.0,"speedup_vs_parent":4.0}` + "\n"
	_ = os.WriteFile(filepath.Join(runDir, "attribution.jsonl"), []byte(ledger), 0o644)
	if err := dispatch([]string{"explain", "--run-dir", runDir, "--json"}); err != nil {
		t.Fatalf("explain json: %v", err)
	}
}

func TestGCPreservesSealedEvalEvidenceAndCleansSharedCaches(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	dbPath := filepath.Join(root, "campaigns.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	cid := "camp-sealed-gc"
	if err := db.EnsureCampaign(ctx, cid, cid); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     cid,
		BaselineSHA256: "b001",
		ConfigJSON:     `{"cases":[1]}`,
		StartedAt:      "2026-12-27T08:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	reason := "finished"
	if err := db.UpdateCampaignProgress(ctx, cid, nil, 0, "closed", &reason, "2026-12-27T08:05:00Z"); err != nil {
		t.Fatal(err)
	}
	campDir := filepath.Join(root, cid)
	confirmDir := filepath.Join(campDir, "eval", "confirm-s1")
	sharedDir := filepath.Join(campDir, "eval", "shared-caches")
	_ = os.MkdirAll(confirmDir, 0o755)
	_ = os.MkdirAll(sharedDir, 0o755)

	paired := filepath.Join(confirmDir, "paired.json")
	claimRef := filepath.Join(confirmDir, "claim-reference.json")
	claimSub := filepath.Join(confirmDir, "claim-subject.json")
	scratchFile := filepath.Join(confirmDir, "tmp.bin")
	customSealed := filepath.Join(campDir, "eval", "screen-s1", "custom-sealed.txt")
	_ = os.MkdirAll(filepath.Dir(customSealed), 0o755)
	bigCache := filepath.Join(sharedDir, "big.bin")

	for _, f := range []struct{ p, c string }{
		{paired, `{"ok":true}`},
		{claimRef, `{"cells":{}}`},
		{claimSub, `{"cells":{}}`},
		{scratchFile, "scratch"},
		{customSealed, "sealed-extra"},
		{bigCache, strings.Repeat("x", 4096)},
	} {
		if err := os.WriteFile(f.p, []byte(f.c), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := db.RecordSealedManifest(ctx, cid, root, []string{
		filepath.Join(cid, "eval", "confirm-s1", "paired.json"),
		filepath.Join(cid, "eval", "confirm-s1", "claim-reference.json"),
		filepath.Join(cid, "eval", "confirm-s1", "claim-subject.json"),
		filepath.Join(cid, "eval", "screen-s1", "custom-sealed.txt"),
	}); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	if err := dispatch([]string{"gc", "--root", root, "--retention-days", "0"}); err != nil {
		t.Fatalf("dispatch gc: %v", err)
	}
	if _, err := os.Stat(sharedDir); !os.IsNotExist(err) {
		t.Fatalf("expected shared-caches removed, err=%v", err)
	}
	if _, err := os.Stat(scratchFile); !os.IsNotExist(err) {
		t.Fatalf("expected unsealed confirm scratch removed, err=%v", err)
	}
	for _, keep := range []string{paired, claimRef, claimSub, customSealed} {
		if _, err := os.Stat(keep); err != nil {
			t.Fatalf("expected sealed file preserved %s: %v", keep, err)
		}
	}
	svc := &search.CampaignService{Root: root}
	audit, err := svc.Audit(ctx, cid)
	if err != nil {
		t.Fatalf("Audit: %v", err)
	}
	for _, chk := range audit.Checks {
		if chk.Name == "sealed_manifests" {
			if !chk.Passed || !strings.Contains(chk.Detail, "missing_local=0") {
				t.Fatalf("sealed_manifests audit failed after gc: %+v", chk)
			}
			return
		}
	}
	t.Fatalf("sealed_manifests check not found in audit: %+v", audit.Checks)
}

func TestMCPWriteConfigNullJSONAndDisabledSentinel(t *testing.T) {
	dir := t.TempDir()
	nullCfg := filepath.Join(dir, "null.json")
	if err := os.WriteFile(nullCfg, []byte("null\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := dispatch([]string{"mcp", "--write-config", nullCfg}); err == nil || !strings.Contains(err.Error(), "top-level JSON value must be an object") {
		t.Fatalf("expected clean error on JSON null config, got %v", err)
	}

	noneCfg := filepath.Join(dir, "none.json")
	t.Setenv("KARSI_HOME", "disabled")
	if err := dispatch([]string{"mcp", "--root", "none", "--kb-dir", "off", "--write-config", noneCfg}); err != nil {
		t.Fatalf("mcp --write-config with disabled sentinels: %v", err)
	}
	raw, err := os.ReadFile(noneCfg)
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		MCPServers map[string]struct {
			Args []string          `json:"args"`
			Env  map[string]string `json:"env"`
		} `json:"mcpServers"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	srv := doc.MCPServers["kernel-agent-rsi"]
	argsJoined := strings.Join(srv.Args, " ")
	if !strings.Contains(argsJoined, "--root none") || !strings.Contains(argsJoined, "--kb-dir off") {
		t.Fatalf("expected disabled sentinels preserved verbatim in args, got %v", srv.Args)
	}
	if srv.Env["KARSI_HOME"] != "disabled" {
		t.Fatalf("expected KARSI_HOME=disabled preserved verbatim, got %v", srv.Env)
	}
}

func TestReleaseWorkflowGuardsManualTagDispatch(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", ".github", "workflows", "release.yml"))
	if err != nil {
		t.Fatal(err)
	}
	s := string(raw)
	if !strings.Contains(s, `if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')`) {
		t.Fatalf("release.yml publish job must require github.event_name == 'push' alongside v-tag ref")
	}
	if !strings.Contains(s, `"${{ github.event_name }}" == "push" && "${{ github.ref }}" == refs/tags/v*`) {
		t.Fatalf("release.yml Determine version step must only take tag ref version on push events")
	}
}
