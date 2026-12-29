package search

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestOperatorContractGatewayZeroFPGateAndHistoricalReplay(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	runtimeRoot := filepath.Join(tmp, ".karsi")

	ctrlPath := filepath.Join(tmp, "vec_scale_op.py")
	champPath := filepath.Join(tmp, "champ_fast.py")

	if err := os.WriteFile(ctrlPath, []byte(`def run(x, mask, scale):
    return [0.0 if m < 0 else float(v) * scale for v, m in zip(x, mask)]
`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(champPath, []byte(`def run(x, mask, scale):
    s = float(scale)
    out = [0.0] * len(x)
    for i, m in enumerate(mask):
        if m >= 0:
            out[i] = float(x[i]) * s
    return out
`), 0o644); err != nil {
		t.Fatal(err)
	}

	probeScript := `import argparse, importlib.util, sys
def load(name, p):
    sp = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m
ap = argparse.ArgumentParser()
ap.add_argument("--control", required=True)
ap.add_argument("--candidate", required=True)
ap.add_argument("--case", default="")
args = ap.parse_args()
ctrl = load("ctrl", args.control)
cand = load("cand", args.candidate)
cases = [
    ("scattered_neg1_mask", [1.5, -2.0, 3.25, 4.0], [-1, 5, -1, 2], 0.5),
    ("all_neg1_empty_row", [9.0, -4.0], [-1, -1], 2.0),
]
for cname, x, mask, sc in cases:
    if args.case and args.case != cname:
        continue
    xc = list(x)
    snap = list(xc)
    want = ctrl.run(list(x), list(mask), sc)
    got = cand.run(xc, list(mask), sc)
    if xc != snap:
        print(f"P2: {cname}: input x mutated in place", file=sys.stderr)
        sys.exit(1)
    if len(got) != len(want) or any(abs(a - b) > 1e-5 for a, b in zip(got, want)):
        print(f"P1: {cname}: output mismatch got={got} want={want}", file=sys.stderr)
        sys.exit(1)
`

	var callSeq atomic.Int32
	var thinkingEnabledCount atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var reqObj map[string]any
		if json.Unmarshal(body, &reqObj) == nil {
			enabled := false
			if re, ok := reqObj["reasoning_effort"].(string); ok {
				lv := strings.ToLower(strings.TrimSpace(re))
				if lv != "" && lv != "none" && lv != "off" && lv != "disabled" {
					enabled = true
				}
			}
			if th, ok := reqObj["thinking"].(map[string]any); ok {
				if typ, ok := th["type"].(string); ok && strings.EqualFold(strings.TrimSpace(typ), "enabled") {
					enabled = true
				}
			}
			if enabled {
				thinkingEnabledCount.Add(1)
			}
		}
		n := callSeq.Add(1)
		var contract harness.OperatorContract
		if n == 1 {
			// Call 1 returns an overbroad rule that false-positives on champ_fast.py (`enumerate` banned!).
			contract = harness.OperatorContract{
				Schema: harness.OperatorContractSchemaV1,
				Task:   "vec_scale_op",
				Preconditions: []harness.PreconditionSpec{
					{ID: "P1", Category: "overbroad", Statement: "no enumerate", StaticPattern: `enumerate\(`, StaticMustNotMatch: true},
				},
			}
		} else {
			// Call 2 returns a valid 0-FP formal precondition + micro-counterexample contract.
			contract = harness.OperatorContract{
				Schema:    harness.OperatorContractSchemaV1,
				Task:      "vec_scale_op",
				RunnerCmd: []string{"python3", "{script}", "--control", "{control}", "--candidate", "{candidate}", "--case", "{case_name}"},
				Preconditions: []harness.PreconditionSpec{
					{ID: "P1", Category: "masking", Statement: "Entries with mask[i] < 0 must output 0.0 at arbitrary scattered positions."},
					{ID: "P2", Category: "purity", Statement: "run(x, mask, scale) must not mutate input buffer x in place."},
				},
				MicroCases: []harness.MicroCounterexampleSpec{
					{Name: "scattered_neg1_mask", PreconditionID: "P1", Summary: "Non-prefix -1 mask positions", ScriptBody: probeScript},
					{Name: "all_neg1_empty_row", PreconditionID: "P2", Summary: "All -1 mask and input purity check", ScriptBody: probeScript},
				},
			}
		}
		cb, _ := json.Marshal(contract)
		resp := map[string]any{
			"id": "chatcmpl-test",
			"choices": []map[string]any{
				{"index": 0, "message": map[string]any{"role": "assistant", "content": string(cb)}, "finish_reason": "stop"},
			},
			"usage": map[string]any{"prompt_tokens": 120, "completion_tokens": 90, "total_tokens": 210},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer srv.Close()

	// 1. Overbroad contract that flags CONFIRMED champion must be rejected by zero-FP gate and NOT persisted.
	_, _, err := ExtractAndGateOperatorContract(ctx, ContractExtractOptions{
		RuntimeRoot:   runtimeRoot,
		Task:          "vec_scale_op",
		ControlPath:   ctrlPath,
		ChampionPaths: []string{champPath},
		BaseURL:       srv.URL + "/v1",
		Model:         "test-extractor",
		AllowNoAPIKey: true,
		WorkDir:       tmp,
	})
	if err == nil || !strings.Contains(err.Error(), "false-positive on CONFIRMED champion") {
		t.Fatalf("expected zero-FP gate to reject overbroad contract on champion, got err=%v", err)
	}
	if _, serr := os.Stat(store.ContractPath(runtimeRoot, "vec_scale_op")); serr == nil {
		t.Fatalf("rejected contract must not be persisted to %s", store.ContractPath(runtimeRoot, "vec_scale_op"))
	}

	// 2. Valid 0-FP contract passes gate, persists to .karsi/contracts/vec_scale_op.json, and round-trips by SHA-256.
	saved, savedPath, err := ExtractAndGateOperatorContract(ctx, ContractExtractOptions{
		RuntimeRoot:   runtimeRoot,
		Task:          "vec_scale_op",
		ControlPath:   ctrlPath,
		ChampionPaths: []string{champPath},
		BaseURL:       srv.URL + "/v1",
		Model:         "test-extractor",
		AllowNoAPIKey: true,
		WorkDir:       tmp,
	})
	if err != nil {
		t.Fatalf("ExtractAndGateOperatorContract valid call failed: %v", err)
	}
	if gotCalls, gotThink := callSeq.Load(), thinkingEnabledCount.Load(); gotCalls != 2 || gotThink != gotCalls {
		t.Fatalf("expected thinking/reasoning_effort explicitly enabled on every gateway request, got %d/%d", gotThink, gotCalls)
	}
	if savedPath != store.ContractPath(runtimeRoot, "vec_scale_op") || saved.SHA256 == "" {
		t.Fatalf("unexpected saved contract path=%s sha=%s", savedPath, saved.SHA256)
	}
	reloaded, foundPath, err := harness.DiscoverOperatorContract(runtimeRoot, ctrlPath, "vec_scale_op")
	if err != nil || reloaded == nil || foundPath != savedPath || reloaded.SHA256 != saved.SHA256 {
		t.Fatalf("DiscoverOperatorContract mismatch: reloaded=%+v path=%s err=%v", reloaded, foundPath, err)
	}
	bySHA, shaPath, err := harness.LoadOperatorContractBySHA(runtimeRoot, saved.SHA256)
	if err != nil || bySHA == nil || shaPath != savedPath || bySHA.Task != "vec_scale_op" {
		t.Fatalf("LoadOperatorContractBySHA mismatch: got=%+v path=%s err=%v", bySHA, shaPath, err)
	}
	// Verify tamper detection on corrupted SHA-256.
	tamperedPath := filepath.Join(tmp, "tampered_contract.json")
	tamperedBytes, _ := os.ReadFile(savedPath)
	tamperedStr := strings.Replace(string(tamperedBytes), `"vec_scale_op"`, `"tampered_task"`, 1)
	if err := os.WriteFile(tamperedPath, []byte(tamperedStr), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, terr := harness.LoadOperatorContract(tamperedPath); terr == nil || !strings.Contains(terr.Error(), "tampered operator contract") {
		t.Fatalf("expected tamper error on modified contract payload, got err=%v", terr)
	}

	// Verify cross-operator isolation in collectConfirmedChampionSources: a CONFIRMED champion belonging to
	// a different operator in campaigns.db must never be mixed into vec_scale_op's zero-FP champion set.
	db, err := store.Open(store.CampaignsDBPath(runtimeRoot))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	otherSHA := strings.Repeat("a", 64)
	otherMeta, _ := json.Marshal(CampaignSpec{Optimize: OptimizeConfig{ControlPath: "/work/unrelated_other_op.py"}})
	if err := db.CreateCampaign(ctx, store.Campaign{
		ID:           "other-camp",
		Name:         "other-camp",
		State:        "active",
		MetadataJSON: string(otherMeta),
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "other-camp", BaselineSHA256: otherSHA}); err != nil {
		t.Fatal(err)
	}
	if err := db.PutCampaignSource(ctx, store.CampaignSource{
		CampaignID: "other-camp", SHA256: otherSHA, Ext: ".py", Role: "submission", Content: "def completely_different_sig(z): return z\n",
	}); err != nil {
		t.Fatal(err)
	}
	otherSub, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "sub-other-confirm", CampaignID: "other-camp", DedupKey: "confirm-other", Purpose: store.PurposeConfirm, SourceSHA256: otherSHA, SourceExt: ".py",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, otherSub.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"CONFIRMED","source_sha256":"` + otherSHA + `"}`,
	}); err != nil {
		t.Fatal(err)
	}

	sameSHA := strings.Repeat("b", 64)
	sameMeta, _ := json.Marshal(CampaignSpec{Optimize: OptimizeConfig{ControlPath: "/work/vec_scale_op.py"}})
	if err := db.CreateCampaign(ctx, store.Campaign{
		ID:           "same-camp",
		Name:         "same-camp",
		State:        "active",
		MetadataJSON: string(sameMeta),
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "same-camp", BaselineSHA256: sameSHA}); err != nil {
		t.Fatal(err)
	}
	if err := db.PutCampaignSource(ctx, store.CampaignSource{
		CampaignID: "same-camp", SHA256: sameSHA, Ext: ".py", Role: "submission", Content: "def run(x, mask, scale): return [0.0 if m < 0 else float(v) * float(scale) for v, m in zip(x, mask)]\n",
	}); err != nil {
		t.Fatal(err)
	}
	sameSub, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "sub-same-confirm", CampaignID: "same-camp", DedupKey: "confirm-same", Purpose: store.PurposeConfirm, SourceSHA256: sameSHA, SourceExt: ".py",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sameSub.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"CONFIRMED","source_sha256":"` + sameSHA + `"}`,
	}); err != nil {
		t.Fatal(err)
	}

	svc := &CampaignService{Root: runtimeRoot}
	gotChamps, cerr := svc.collectConfirmedChampionSources(ctx, db, "vec_scale_op", ".py")
	if cerr != nil {
		t.Fatalf("collectConfirmedChampionSources: %v", cerr)
	}
	if len(gotChamps) != 1 || !strings.Contains(filepath.Base(gotChamps[0]), sameSHA) {
		t.Fatalf("expected strictly 1 same-operator champion (%s) and 0 cross-operator leakage, got %v", sameSHA, gotChamps)
	}

	// Real StartLedger campaigns leave MetadataJSON as "{}" and store Optimize.ControlPath in CampaignContract.ConfigJSON;
	// verify >8 distinct champions are all collected without truncation and duplicate SHAs are deduplicated.
	contractCfg, _ := json.Marshal(CampaignSpec{Optimize: OptimizeConfig{ControlPath: "/work/vec_scale_op.py"}})
	for i := range 10 {
		cid := fmt.Sprintf("contract-only-camp-%02d", i)
		shaHex := fmt.Sprintf("%064x", i+100)
		if i == 9 {
			shaHex = sameSHA // duplicate of same-camp champion must deduplicate
		}
		if err := db.CreateCampaign(ctx, store.Campaign{ID: cid, Name: cid, State: "active"}); err != nil {
			t.Fatal(err)
		}
		if err := db.CreateCampaignContract(ctx, store.CampaignContract{
			CampaignID:     cid,
			ConfigJSON:     string(contractCfg),
			BaselineSHA256: shaHex,
		}); err != nil {
			t.Fatal(err)
		}
		if err := db.PutCampaignSource(ctx, store.CampaignSource{
			CampaignID: cid, SHA256: shaHex, Ext: ".py", Role: "submission",
			Content: fmt.Sprintf("# champ %d\ndef run(x, mask, scale): return [0.0 if m < 0 else float(v) * float(scale) for v, m in zip(x, mask)]\n", i),
		}); err != nil {
			t.Fatal(err)
		}
		cSub, _, err := db.ReserveSubmission(ctx, store.Submission{
			ID: "sub-" + cid, CampaignID: cid, DedupKey: "confirm-" + cid, Purpose: store.PurposeConfirm, SourceSHA256: shaHex, SourceExt: ".py",
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, cSub.ID, store.SubmissionOutcome{
			State:      store.SubmissionDone,
			ResultJSON: `{"verdict":"CONFIRMED","source_sha256":"` + shaHex + `"}`,
		}); err != nil {
			t.Fatal(err)
		}
		reason := "finished"
		if err := db.UpdateCampaignProgress(ctx, cid, nil, 0, "closed", &reason); err != nil {
			t.Fatal(err)
		}
	}
	allChamps, cerr := svc.collectConfirmedChampionSources(ctx, db, "vec_scale_op", ".py")
	if cerr != nil {
		t.Fatalf("collectConfirmedChampionSources(>8 contract-only): %v", cerr)
	}
	if len(allChamps) != 10 {
		t.Fatalf("expected 10 unique confirmed champions across MetadataJSON + ConfigJSON without 8-item cap, got %d: %v", len(allChamps), allChamps)
	}

	// 3. Different correct rewrites pass with every probe run, and each defect is charged to the rule that it breaks.
	// The replay of historical kernels needs a GPU and the recorded corpus, so it is not part of this test.
	probe := func(name, body string) harness.MicroEvalReport {
		t.Helper()
		p := filepath.Join(tmp, name+".py")
		if err := os.WriteFile(p, []byte("def run(x, mask, scale):\n"+body), 0o644); err != nil {
			t.Fatal(err)
		}
		rep, err := harness.RunMicroCounterexamples(ctx, reloaded, ctrlPath, p, tmp)
		if err != nil {
			t.Fatal(err)
		}
		return rep
	}
	for name, body := range map[string]string{
		"ok_two_pass": "    out = [float(v) * scale for v in x]\n    for i, m in enumerate(mask):\n        if m < 0: out[i] = 0.0\n    return out\n",
		"ok_gather":   "    out = [0.0] * len(x)\n    for i in [i for i, m in enumerate(mask) if m >= 0]: out[i] = x[i] * scale\n    return out\n",
		"ok_copy":     "    x = list(x)\n    for i in range(len(x)): x[i] = x[i] * scale * (mask[i] >= 0)\n    return x\n",
	} {
		if rep := probe(name, body); !rep.Verified() || rep.CasesRun != 2 {
			t.Errorf("%s: %+v", name, rep)
		}
	}
	for name, c := range map[string]struct{ body, rule string }{
		"bad_mutate":      {"    for i in range(len(x)): x[i] = 0.0 if mask[i] < 0 else x[i] * scale\n    return list(x)\n", "P2"},
		"bad_tail_mask":   {"    n = sum(m >= 0 for m in mask)\n    return [v * scale if i < n else 0.0 for i, v in enumerate(x)]\n", "P1"},
		"bad_no_mask":     {"    return [v * scale for v in x]\n", "P1"},
		"bad_no_scale":    {"    return [0.0 if m < 0 else v for v, m in zip(x, mask)]\n", "P1"},
		"bad_drops_tail":  {"    return [0.0 if m < 0 else v * scale for v, m in zip(x, mask)][:-1]\n", "P1"},
		"bad_first_probe": {"    return [0.0 if m < 0 else v * scale for v, m in zip(x, mask)] if any(m >= 0 for m in mask) else [1.0] * len(x)\n", "P1"},
	} {
		if rep := probe(name, c.body); rep.Passed || rep.ViolatedPreconditionID != c.rule {
			t.Errorf("%s: want a violation of %s, got %+v", name, c.rule, rep)
		}
	}

	// 4. Verify all 6 shipped real operator contracts load cleanly, enforce static preconditions, and pass valid signatures.
	shippedTasks := []struct {
		task      string
		validStub string
		badStub   string
	}{
		{
			task:      "mla_paged_decode",
			validStub: "def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):\n    _ = (ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale)\n    return q_nope, q_pe\n",
			badStub:   "def wrong_entry(x):\n    return x\n",
		},
		{
			task:      "dsa_sparse_attention",
			validStub: "def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):\n    _ = (ckv_cache, kpe_cache, sparse_indices, sm_scale)\n    return q_nope, q_pe\n",
			badStub:   "def run(only_one_arg):\n    return only_one_arg\n",
		},
		{
			task:      "ds_fused_add_rmsnorm_h7168",
			validStub: "def run(hidden_states, residual, weight):\n    _ = (residual, weight)\n    return hidden_states\n",
			badStub:   "def run(only_two, args):\n    return only_two\n",
		},
		{
			task:      "chunk_delta_rule_output",
			validStub: "import torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self, chunk_size=64, scale=None):\n        super().__init__()\n        self.cs = (chunk_size, scale)\n    def forward(self, q, k, v, h, g):\n        _ = (q, k, h, g)\n        return v\n",
			badStub:   "def syntax_error(:\n",
		},
		{
			task:      "dit_adaln_softcap_gate_residual",
			validStub: "import torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self, hidden_size=3072, eps=1e-6, softcap=30.0):\n        super().__init__()\n        self.cfg = (hidden_size, eps, softcap)\n    def forward(self, x, residual, cond):\n        _ = (residual, cond)\n        return x\n",
			badStub:   "def syntax_error(:\n",
		},
		{
			task:      "muse_swa_qknorm_gated_decode",
			validStub: "import torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self, num_heads=32, num_kv_heads=2, head_dim=128, window_size=2048, extra_query_scale=1.15, rms_eps=1e-6):\n        super().__init__()\n        self.cfg = (num_heads, num_kv_heads, head_dim, window_size, extra_query_scale, rms_eps)\n    def forward(self, q, k_cache, v_cache, cache_seqlens, attn_gate):\n        _ = (q, k_cache, v_cache, cache_seqlens)\n        return attn_gate\n",
			badStub:   "class Model:\n    def forward(self, q, k_cache):\n        return q\n",
		},
	}
	for _, st := range shippedTasks {
		c, cpath, derr := harness.DiscoverOperatorContract("", "", st.task)
		if derr != nil || c == nil {
			t.Fatalf("expected shipped contract for %s, got c=%v path=%s err=%v", st.task, c, cpath, derr)
		}
		if len(c.Preconditions) < 4 || len(c.MicroCases) == 0 {
			t.Fatalf("shipped contract %s incomplete: pre=%d micro=%d", st.task, len(c.Preconditions), len(c.MicroCases))
		}
		validFile := filepath.Join(tmp, "valid_"+st.task+".py")
		if err := os.WriteFile(validFile, []byte(st.validStub), 0o644); err != nil {
			t.Fatal(err)
		}
		if n := len(c.MicroCases[0].SubCases); n < 5 {
			t.Errorf("shipped contract %s maps only %d probes to preconditions", st.task, n)
		}
		validRep, verr := harness.RunMicroCounterexamples(ctx, c, validFile, validFile, tmp)
		if verr != nil || !validRep.Passed {
			t.Fatalf("expected shipped contract %s to pass validStub with 0 FP, got rep=%+v err=%v", st.task, validRep, verr)
		}
		badFile := filepath.Join(tmp, "bad_"+st.task+".py")
		if err := os.WriteFile(badFile, []byte(st.badStub), 0o644); err != nil {
			t.Fatal(err)
		}
		badRep, berr := harness.RunMicroCounterexamples(ctx, c, validFile, badFile, tmp)
		if berr != nil || badRep.Passed || badRep.ViolatedPreconditionID == "" {
			t.Fatalf("expected shipped contract %s to catch broken signature/syntax stub, got rep=%+v err=%v", st.task, badRep, berr)
		}
	}
}
