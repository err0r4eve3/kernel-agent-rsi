package search

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestAuditCatchesDeletedAndRelocatedSealedManifests(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	origRoot := t.TempDir()
	cloneRoot := t.TempDir()
	campID := "seal-check"
	origDir := filepath.Join(origRoot, campID)
	cloneDir := filepath.Join(cloneRoot, campID)
	if err := os.MkdirAll(filepath.Join(origDir, "sources"), 0o755); err != nil {
		t.Fatal(err)
	}
	baseSrc := "int base(void) { return 0; }\n"
	baseSHA := hashContent(baseSrc)
	srcFile := filepath.Join(origDir, "sources", baseSHA+".c")
	repFile := filepath.Join(origDir, "report.json")
	if err := os.WriteFile(srcFile, []byte(baseSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(repFile, []byte(`{"ok":true}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	db, err := store.Open(store.CampaignsDBPath(origRoot))
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: campID, State: "closed"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: campID, ConfigJSON: `{"optimize":{"cases":[1]}}`, BaselineSHA256: baseSHA,
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.PutCampaignSource(ctx, store.CampaignSource{
		CampaignID: campID, SHA256: baseSHA, Ext: ".c", Role: "baseline", Content: baseSrc,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := db.RecordSealedManifest(ctx, campID, "/", []string{
		strings.TrimPrefix(filepath.Clean(srcFile), "/"),
		strings.TrimPrefix(filepath.Clean(repFile), "/"),
	}); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	// Copy ledger + campaign directory into cloneRoot.
	copyFileBytes := func(src, dst string) {
		t.Helper()
		b, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(dst, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	copyFileBytes(store.CampaignsDBPath(origRoot), store.CampaignsDBPath(cloneRoot))
	copyFileBytes(srcFile, filepath.Join(cloneDir, "sources", baseSHA+".c"))
	copyFileBytes(repFile, filepath.Join(cloneDir, "report.json"))

	findSealCheck := func(rep CampaignAuditReport) AuditCheck {
		t.Helper()
		for _, chk := range rep.Checks {
			if chk.Name == "sealed_manifests" {
				return chk
			}
		}
		t.Fatalf("sealed_manifests check missing in %+v", rep.Checks)
		return AuditCheck{}
	}

	// Clean clone passes with verified_on_disk=2 missing_local=0 tampered=0.
	cloneSvc := &CampaignService{Root: cloneRoot}
	cleanAudit, err := cloneSvc.Audit(ctx, campID)
	if err != nil {
		t.Fatal(err)
	}
	if chk := findSealCheck(cleanAudit); !chk.Passed || !strings.Contains(chk.Detail, "verified_on_disk=2 missing_local=0 tampered=0") {
		t.Fatalf("clean clone sealed_manifests failed: %+v", chk)
	}

	// Drill A1: Tamper report.json inside cloneRoot while origRoot stays untouched -> MUST fail with tampered=1.
	if err := os.WriteFile(filepath.Join(cloneDir, "report.json"), []byte(`{"tampered":true}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	relocAudit, err := cloneSvc.Audit(ctx, campID)
	if err != nil {
		t.Fatal(err)
	}
	if relocAudit.Passed {
		t.Fatalf("relocated tamper escaped audit: %+v", relocAudit)
	}
	if chk := findSealCheck(relocAudit); chk.Passed || !strings.Contains(chk.Detail, "tampered=1") {
		t.Fatalf("expected tampered=1 on relocated clone, got %+v", chk)
	}

	// Drill A3: Restore report.json, delete sources/ (SQLite mirror still exists) -> MUST fail with missing_local=1.
	copyFileBytes(repFile, filepath.Join(cloneDir, "report.json"))
	if err := os.RemoveAll(filepath.Join(cloneDir, "sources")); err != nil {
		t.Fatal(err)
	}
	delAudit, err := cloneSvc.Audit(ctx, campID)
	if err != nil {
		t.Fatal(err)
	}
	if delAudit.Passed {
		t.Fatalf("deleted sealed source escaped audit: %+v", delAudit)
	}
	if chk := findSealCheck(delAudit); chk.Passed || !strings.Contains(chk.Detail, "missing_local=1") {
		t.Fatalf("expected missing_local=1 after deleting sealed sources/, got %+v", chk)
	}
}

func TestPropertyReplayPermutationInvariance(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	rng := rand.New(rand.NewPCG(20261227, 3003))
	for trial := range 40 {
		nCands := 2 + rng.IntN(4)
		var records []funnel.ScreenRecord
		for c := range nCands {
			candSHA := fmt.Sprintf("cand-%d-%d", trial, c)
			ctrlSHA := fmt.Sprintf("ctrl-%d", trial)
			candUs := 60.0 + float64(rng.IntN(55))
			nPairs := 8
			pairs := make([][]float64, nPairs)
			for p := range nPairs {
				jitter := float64(rng.IntN(5) - 2)
				pairs[p] = []float64{100.0, candUs + jitter}
			}
			row := map[string]any{
				"case":        1,
				"mode":        "public",
				"timing_mode": "warm",
				"correct":     true,
				"schedule":    funnel.BalancedOrder(nPairs),
				"pairs_us":    pairs,
			}
			passed := candUs < 95.0
			records = append(records, funnel.ScreenRecord{
				ID: fmt.Sprintf("scr-%d", c), Stage: "T2", Run: "r1", Cases: []int{1},
				ControlSHA256: ctrlSHA, CandidateSHA256: candSHA, Protocol: "warm-v1",
				Rows: []map[string]any{row}, Passed: passed,
			})
			if rng.IntN(2) == 0 {
				confPassed := passed
				if rng.IntN(4) == 0 {
					confPassed = !passed
				}
				confRow := map[string]any{
					"case": 1, "mode": "public", "timing_mode": "warm", "correct": true,
					"schedule": funnel.BalancedOrder(nPairs), "pairs_us": pairs,
				}
				records = append(records, funnel.ScreenRecord{
					ID: fmt.Sprintf("conf-%d", c), Stage: "T2", Confirmation: true, Run: "r1", Cases: []int{1},
					ControlSHA256: ctrlSHA, CandidateSHA256: candSHA, Protocol: "warm-v1",
					Rows: []map[string]any{confRow}, Passed: confPassed,
				})
			}
		}

		policies := funnel.DefaultReplayPolicies()
		baseRep, err := funnel.Replay(vc, records, policies)
		if err != nil {
			t.Fatal(err)
		}
		if baseRep.Replayable == 0 || len(baseRep.Policies) == 0 {
			t.Fatalf("trial %d: Replay returned empty baseline (replayable=%d policies=%d); permutation check would be vacuous", trial, baseRep.Replayable, len(baseRep.Policies))
		}
		nonEmptyOutcomes := 0
		for _, pr := range baseRep.Policies {
			nonEmptyOutcomes += len(pr.Outcomes)
		}
		if nonEmptyOutcomes == 0 {
			t.Fatalf("trial %d: Replay produced zero policy outcomes across %d records", trial, len(records))
		}
		outcomeKey := func(rep funnel.ReplayReport) string {
			var b strings.Builder
			fmt.Fprintf(&b, "replayable=%d|", rep.Replayable)
			for _, pr := range rep.Policies {
				fmt.Fprintf(&b, "%s:%d/%d/%d/%d|", pr.Policy.Name, pr.Passed, pr.ConfirmedPasses, pr.RefutedPasses, pr.UntestedPasses)
				byID := map[string]funnel.ReplayOutcome{}
				for _, o := range pr.Outcomes {
					byID[o.ID] = o
				}
				for _, r := range records {
					if o, ok := byID[r.ID]; ok {
						conf := "nil"
						if o.Confirmed != nil {
							conf = fmt.Sprintf("%v", *o.Confirmed)
						}
						fmt.Fprintf(&b, "%s=%v:%s:%v;", o.ID, o.Passed, conf, o.Ambiguous)
					}
				}
			}
			return b.String()
		}
		want := outcomeKey(baseRep)

		for perm := range 4 {
			shuf := append([]funnel.ScreenRecord(nil), records...)
			rng.Shuffle(len(shuf), func(i, j int) { shuf[i], shuf[j] = shuf[j], shuf[i] })
			gotRep, err := funnel.Replay(vc, shuf, policies)
			if err != nil {
				t.Fatal(err)
			}
			if got := outcomeKey(gotRep); got != want {
				t.Fatalf("trial %d perm %d replay changed:\n got %s\nwant %s", trial, perm, got, want)
			}
		}
	}
}

func TestPropertyCloseGateTamperAndWriteFailureFailClosed(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(20261227, 4004))

	// Zero-fault control above 10x (12.5x: 100us -> 8us) must confirm and pass GainGate.
	_, ctrlRep := closeWithEvidence(t, 92, 8, nil)
	if ctrlRep.Champion == nil || ctrlRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("sound 12.5x control failed to confirm: %+v conclusion=%q", ctrlRep.Champion, ctrlRep.Conclusion)
	}

	for trial := range 50 {
		// Bitmask over 8 fault classes (guarantee at least one fault active).
		mask := 1 + rng.IntN(255)
		// Write-failure triggers (bits 6 & 7) run through dedicated DB setup path.
		if mask&0xc0 != 0 && rng.IntN(2) == 0 {
			ctx := context.Background()
			root := t.TempDir()
			db, err := store.Open(store.CampaignsDBPath(root))
			if err != nil {
				t.Fatal(err)
			}
			if err := db.CreateCampaign(ctx, store.Campaign{ID: "cw", State: "active"}); err != nil {
				t.Fatal(err)
			}
			if err := db.CreateCampaignContract(ctx, store.CampaignContract{
				CampaignID: "cw", ConfigJSON: `{"optimize":{"control_path":"ref.c","cases":[1],"memory_root":"none"}}`,
				BaselineSHA256: strings.Repeat("0", 64),
			}); err != nil {
				t.Fatal(err)
			}
			sub, _, err := db.ReserveSubmission(ctx, store.Submission{
				CampaignID: "cw", DedupKey: "k", Purpose: store.PurposeConfirm,
				SourceSHA256: strings.Repeat("a", 64), SourceExt: ".c", State: store.SubmissionQueued,
			})
			if err != nil {
				t.Fatal(err)
			}
			dir := filepath.Join(root, "cw")
			win := filepath.Join(dir, "win.c")
			evalDir := filepath.Join(dir, "eval", "confirm-win")
			if err := os.MkdirAll(evalDir, 0o755); err != nil {
				t.Fatal(err)
			}
			base, src := strings.Repeat("0", 64), hashContent("int x;\n")
			var pairs [][]float64
			var env []any
			for range 8 {
				pairs = append(pairs, []float64{100, 80})
				env = append(env, map[string]any{"schema": "kernel-agent-rsi-env/v1", "backend": "noop", "before_percent": 0, "after_percent": 0})
			}
			row := map[string]any{
				"case": 1, "mode": "public", "timing_mode": "warm", "evidence_schema": "kernel-agent-rsi-paired/v1",
				"control_source_sha256": base, "candidate_source_sha256": src, "correct": true, "native_preflight_passed": true,
				"control_native_signature": "a", "candidate_native_signature": "b", "native_changed_between_preflight_and_timing": false,
				"control_cache_dir": "x", "candidate_cache_dir": "y",
				"schedule": funnel.BalancedOrder(8), "pairs_us": pairs,
				"cold_protocols":        map[string]any{"control": env, "candidate": env},
				"environment_protocols": map[string]any{"control": env, "candidate": env},
			}
			raw, _ := json.Marshal(map[string]any{"rows": []any{row}})
			ev := &funnel.RetestEvidence{
				ControlSHA256: base, CandidateSHA256: src, Mode: "public", TimingMode: "warm", PlannedPairs: 8,
				Pairs: map[int]int{1: 8}, StopReason: "full_plan", GainPct: 20, PairedSHA256: hashContent(string(raw)),
				Options: verify.VerdictOptions{FloorPct: 0.5, MinPairs: 3},
			}
			conf := ConfirmOutcome{Verdict: "CONFIRMED", Champion: "win", SourceSHA: src, GainPct: 20, SourcePath: win, Evidence: ev}
			if err := os.WriteFile(win, []byte("int x;\n"), 0o644); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(evalDir, "paired.json"), raw, 0o644); err != nil {
				t.Fatal(err)
			}
			res, _ := json.Marshal(conf)
			if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(res)}); err != nil {
				t.Fatal(err)
			}
			svc := &CampaignService{Root: root}
			o := &openCampaign{Ledger: &campaign.Ledger{ID: "cw", Dir: dir, DB: db}}
			o.contract.BaselineSHA256 = base
			o.spec.Optimize.MemoryRoot = "none"
			if err := o.SealFiles(ctx, win); err != nil {
				t.Fatal(err)
			}
			wantTriggerErr := "boom-seal"
			if mask&0x40 != 0 {
				wantTriggerErr = "boom-review"
				if _, err := db.Raw().ExecContext(ctx, `CREATE TRIGGER block_rev BEFORE INSERT ON reviews WHEN NEW.kind='claim' BEGIN SELECT RAISE(ABORT,'boom-review'); END`); err != nil {
					t.Fatal(err)
				}
			} else {
				if _, err := db.Raw().ExecContext(ctx, `CREATE TRIGGER block_seal BEFORE INSERT ON sealed_manifests WHEN NEW.rel_path LIKE '%report.json' BEGIN SELECT RAISE(ABORT,'boom-seal'); END`); err != nil {
					t.Fatal(err)
				}
			}
			_, closeErr := svc.close(ctx, o, "finished")
			if closeErr == nil || !strings.Contains(closeErr.Error(), wantTriggerErr) {
				t.Fatalf("trial %d write-failure mask=%x: expected close error containing %q, got %v", trial, mask, wantTriggerErr, closeErr)
			}
			ok, _, err := db.GainGate(ctx, "cw")
			if err != nil {
				t.Fatal(err)
			}
			if ok {
				t.Fatalf("trial %d write-failure mask=%x allowed GainGate=true", trial, mask)
			}
			if _, err := datarsi.CurateOnline(ctx, db, datarsi.OnlineCurateConfig{CampaignID: "cw", Scope: "cw", ArchTag: "gfx1100"}); err != nil {
				t.Fatal(err)
			}
			pairsFound, qerr := db.QuerySlowFastPairs(ctx, "cw", "", "", 10)
			if qerr != nil {
				t.Fatalf("trial %d QuerySlowFastPairs: %v", trial, qerr)
			}
			if len(pairsFound) != 0 {
				t.Fatalf("trial %d write-failure leaked %d pairs", trial, len(pairsFound))
			}
			_ = db.Close()
			continue
		}

		// Tamper faults (bits 0..5).
		tamperMask := mask & 0x3f
		if tamperMask == 0 {
			tamperMask = 1 << (trial % 6)
		}
		candUs := 80.0
		claimedPct := 20.0
		if tamperMask&0x20 != 0 {
			candUs = 105.0 // slow sample masquerading as CONFIRMED
			claimedPct = 35.0
		}
		svc, rep := closeWithEvidence(t, claimedPct, candUs, func(row map[string]any, ev *funnel.RetestEvidence, res *ConfirmOutcome) {
			if tamperMask&0x01 != 0 {
				row["correct"] = false
			}
			if tamperMask&0x02 != 0 {
				row["candidate_source_sha256"] = fmt.Sprintf("tampered-%d", trial)
			}
			if tamperMask&0x04 != 0 {
				row["control_source_sha256"] = fmt.Sprintf("wrong-ctrl-%d", trial)
			}
			if tamperMask&0x08 != 0 {
				row["native_preflight_passed"] = false
				row["native_changed_between_preflight_and_timing"] = true
			}
			if tamperMask&0x10 != 0 {
				row["pairs_us"] = row["pairs_us"].([][]float64)[:4]
				row["schedule"] = funnel.BalancedOrder(4)
				for _, k := range []string{"cold_protocols", "environment_protocols"} {
					sides := row[k].(map[string]any)
					row[k] = map[string]any{"control": sides["control"].([]any)[:4], "candidate": sides["candidate"].([]any)[:4]}
				}
				ev.Pairs[1] = 4
				ev.StopReason = "full_plan"
			}
		})
		if rep.Champion != nil && rep.Champion.Verdict == "CONFIRMED" {
			t.Fatalf("trial %d tamper mask=%x escaped close-gate: %+v conclusion=%q", trial, tamperMask, rep.Champion, rep.Conclusion)
		}
		db, err := store.Open(store.CampaignsDBPath(svc.Root))
		if err != nil {
			t.Fatal(err)
		}
		if ok, _, err := db.GainGate(context.Background(), "c1"); err != nil || ok {
			t.Fatalf("trial %d tamper mask=%x allowed GainGate=%v err=%v", trial, tamperMask, ok, err)
		}
		_ = db.Close()
	}
}

func TestPropertyIdentitySensitivity(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(20261227, 5005))

	// 1. CanonicalCodeHash: comments/trailing spaces invariant; indentation/strings/constants/operators strictly sensitive.
	for i := range 60 {
		val := 1 + rng.IntN(99)
		base := fmt.Sprintf("def f(x):\n    if x > 0:\n        s = 'tag_%d'\n        return x + %d\n    return 0\n", i, val)
		baseH := patch.CanonicalCodeHash(base)
		withComment := fmt.Sprintf("def f(x):  # comment %d\n    if x > 0:\n        s = 'tag_%d'   \n        return x + %d  # trailing\n    return 0\n", i*7, i, val)
		if patch.CanonicalCodeHash(withComment) != baseH {
			t.Fatalf("iter %d: comment/trailing-space changed CanonicalCodeHash", i)
		}
		mutations := map[string]string{
			"indent": fmt.Sprintf("def f(x):\n    if x > 0:\n        s = 'tag_%d'\n        return x + %d\n        return 0\n", i, val),
			"string": fmt.Sprintf("def f(x):\n    if x > 0:\n        s = 'other_%d'\n        return x + %d\n    return 0\n", i, val),
			"const":  fmt.Sprintf("def f(x):\n    if x > 0:\n        s = 'tag_%d'\n        return x + %d\n    return 0\n", i, val+1),
			"op":     fmt.Sprintf("def f(x):\n    if x > 0:\n        s = 'tag_%d'\n        return x - %d\n    return 0\n", i, val),
		}
		for name, mut := range mutations {
			if patch.CanonicalCodeHash(mut) == baseH {
				t.Fatalf("iter %d mutation %s collided with CanonicalCodeHash", i, name)
			}
		}
	}

	// 2. eagleStudyID: map insertion order invariant; prefix/keys/values/source/timing context strictly sensitive.
	for i := range 60 {
		k1, k2 := fmt.Sprintf("BLK_%d", i), fmt.Sprintf("WARP_%d", i)
		gridA := map[string][]string{k1: {"32", "64"}, k2: {"4", "8"}}
		gridB := map[string][]string{k2: {"4", "8"}, k1: {"32", "64"}}
		src := fmt.Sprintf("warm|cases=[1,2]|flush=0\x00kernel_%d", i)
		base := eagleStudyID("sweep:c1:r", gridA, src)
		if eagleStudyID("sweep:c1:r", gridB, src) != base {
			t.Fatalf("iter %d: map order changed eagleStudyID", i)
		}
		variants := map[string]string{
			"prefix": eagleStudyID("sweep:c2:r", gridA, src),
			"key":    eagleStudyID("sweep:c1:r", map[string][]string{k1 + "_X": {"32", "64"}, k2: {"4", "8"}}, src),
			"val":    eagleStudyID("sweep:c1:r", map[string][]string{k1: {"64", "128"}, k2: {"4", "8"}}, src),
			"timing": eagleStudyID("sweep:c1:r", gridA, fmt.Sprintf("cold|cases=[1,2]|flush=0\x00kernel_%d", i)),
			"cases":  eagleStudyID("sweep:c1:r", gridA, fmt.Sprintf("warm|cases=[1,3]|flush=0\x00kernel_%d", i)),
			"flush":  eagleStudyID("sweep:c1:r", gridA, fmt.Sprintf("warm|cases=[1,2]|flush=4096\x00kernel_%d", i)),
			"source": eagleStudyID("sweep:c1:r", gridA, fmt.Sprintf("warm|cases=[1,2]|flush=0\x00kernel_%d_b", i)),
		}
		for name, got := range variants {
			if got == base {
				t.Fatalf("iter %d variant %s collided in eagleStudyID", i, name)
			}
		}
	}

	// 3. adapter.HarnessDigest + live RunCmdAdapterCLI cache separation.
	dir := t.TempDir()
	hA, hB := filepath.Join(dir, "h_a.py"), filepath.Join(dir, "h_b.py")
	if err := os.WriteFile(hA, []byte("v1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(hB, []byte("v1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	dA, err := adapter.HarnessDigest([]string{"h_a.py"}, dir)
	if err != nil {
		t.Fatal(err)
	}
	dB, err := adapter.HarnessDigest([]string{"h_b.py"}, dir)
	if err != nil {
		t.Fatal(err)
	}
	if dA == dB {
		t.Fatalf("different harness filenames collided: %s", dA)
	}
	if err := os.WriteFile(hA, []byte("v2\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	dA2, err := adapter.HarnessDigest([]string{"h_a.py"}, dir)
	if err != nil || dA2 == dA {
		t.Fatalf("harness content change collided: %s vs %s (err=%v)", dA, dA2, err)
	}

	refLog := filepath.Join(dir, "ref.log")
	srcFile := filepath.Join(dir, "k.c")
	_ = os.WriteFile(srcFile, []byte("int k(void){return 0;}\n"), 0o644)
	// ReferenceCmd depends ONLY on refVer (never embeds mode/seed/caseID), so mode/seed/caseID
	// cache isolation is tested purely via cache-key separation without confounding command text.
	runPreflight := func(refVer, mode string, seed, caseID int) {
		t.Helper()
		spec := adapter.CmdAdapterSpec{
			ReferenceCmd: []string{"/bin/sh", "-c", fmt.Sprintf(`echo "%s" >> %q; echo %s > "$1"`, refVer, refLog, refVer), "sh", "{ref_out}"},
			CheckCmd:     []string{"/bin/sh", "-c", `test -s "$1"`, "sh", "{ref_out}"},
			BenchCmd:     []string{"/bin/sh", "-c", `echo '[10.0]'`},
			RefCacheDir:  filepath.Join(dir, "refs"),
		}
		raw, _ := json.Marshal(spec)
		specPath := filepath.Join(dir, "spec.json")
		_ = os.WriteFile(specPath, raw, 0o644)
		var out bytes.Buffer
		err := adapter.RunCmdAdapterCLI([]string{
			"preflight", "--spec", specPath, "--source", srcFile,
			"--cache-dir", filepath.Join(dir, "cache"),
			"--case", fmt.Sprintf("%d", caseID), "--mode", mode, "--seed", fmt.Sprintf("%d", seed),
		}, &out)
		if err != nil {
			t.Fatalf("RunCmdAdapterCLI(%s,%s,%d,%d): %v", refVer, mode, seed, caseID, err)
		}
	}
	runPreflight("v1", "public", 10, 1)
	// Exact repeat MUST hit the ref cache (no new line in refLog).
	runPreflight("v1", "public", 10, 1)
	if b, _ := os.ReadFile(refLog); len(strings.Fields(string(b))) != 1 {
		t.Fatalf("expected identical preflight to hit ref cache (1 generation), got %q", string(b))
	}
	runPreflight("v2", "public", 10, 1)
	runPreflight("v2", "private", 10, 1)
	runPreflight("v2", "private", 11, 1)
	runPreflight("v2", "private", 11, 2)
	b, _ := os.ReadFile(refLog)
	if lines := strings.Fields(string(b)); len(lines) != 5 {
		t.Fatalf("expected 5 distinct reference generations across identity mutations (with 1 cache hit), got %d (%v)", len(lines), lines)
	}

	// 4. Strict hardware/wave isolation (including same-arch different-wave isolation on gfx1100 wave32 vs wave64).
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, tc := range []struct {
		cid, arch string
		wave      int
	}{
		{"c-cuda", "sm_89", 32},
		{"c-rocm", "gfx1100", 64},
		{"c-rocm-w32", "gfx1100", 32},
		{"c-maca", "c600", 64},
	} {
		_ = db.CreateCampaign(context.Background(), store.Campaign{ID: tc.cid, State: "active"})
		if _, err := db.PromoteGain(context.Background(), store.GainPromotion{
			CampaignID: tc.cid, EvidenceID: tc.cid + "-e", PairOnly: true,
			Pair: store.SlowFastPair{
				BottleneckTag: "tiling", ArchTag: tc.arch, WaveWidth: tc.wave,
				BeforeSlice: "a-" + tc.cid, AfterSlice: "b-" + tc.cid,
				Verified: true, MonotoneAllShapes: true,
			},
		}); err != nil {
			t.Fatal(err)
		}
	}
	cudaPairs, err := db.QuerySlowFastPairsRanked(context.Background(), store.SlowFastQuery{
		BottleneckTag: "tiling", ArchTag: "sm_89", WaveWidth: 32, StrictHardwareVeto: true, Limit: 10,
	})
	if err != nil || len(cudaPairs) != 1 || cudaPairs[0].CampaignID != "c-cuda" {
		t.Fatalf("wave32 isolation failed: %+v err=%v", cudaPairs, err)
	}
	rocmPairs, err := db.QuerySlowFastPairsRanked(context.Background(), store.SlowFastQuery{
		BottleneckTag: "tiling", ArchTag: "gfx1100", WaveWidth: 64, StrictHardwareVeto: true, Limit: 10,
	})
	if err != nil || len(rocmPairs) != 1 || rocmPairs[0].CampaignID != "c-rocm" {
		t.Fatalf("gfx1100 wave64 isolation failed (must exclude same-arch wave32): %+v err=%v", rocmPairs, err)
	}
	rocmW32Pairs, err := db.QuerySlowFastPairsRanked(context.Background(), store.SlowFastQuery{
		BottleneckTag: "tiling", ArchTag: "gfx1100", WaveWidth: 32, StrictHardwareVeto: true, Limit: 10,
	})
	if err != nil || len(rocmW32Pairs) != 1 || rocmW32Pairs[0].CampaignID != "c-rocm-w32" {
		t.Fatalf("gfx1100 wave32 isolation failed (must exclude same-arch wave64): %+v err=%v", rocmW32Pairs, err)
	}
}
