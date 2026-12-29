package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func writeLatencyShellAdapterSpec(t *testing.T, dir, compileFailMsg, inspectJSON string) (string, string) {
	t.Helper()
	harnessSh := filepath.Join(dir, "harness.sh")
	compileCheck := ""
	if compileFailMsg != "" {
		compileCheck = fmt.Sprintf("  if grep -q BROKEN_COMPILE \"$src\"; then echo %q >&2; exit 1; fi\n", compileFailMsg)
	}
	script := "#!/bin/sh\nsrc=\"$2\"\ncase \"$1\" in\ncompile)\n" + compileCheck +
		"  cp \"$src\" \"$3\" ;;\n" +
		"check) exit 0 ;;\n" +
		"bench) sed -n 's/.*latency_us = \\([0-9]*\\).*/[\\1.0, \\1.0, \\1.0, \\1.0]/p' \"$src\" ;;\n" +
		"inspect) echo '" + inspectJSON + "' ;;\n" +
		"esac\n"
	if err := os.WriteFile(harnessSh, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specBytes, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{harnessSh, "compile", "{source}", "{artifact}"},
		CheckCmd:   []string{harnessSh, "check", "{source}"},
		BenchCmd:   []string{harnessSh, "bench", "{source}"},
		InspectCmd: []string{harnessSh, "inspect", "{cases}"},
	})
	if err := os.WriteFile(specPath, specBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	return harnessSh, specPath
}

func TestCampaignSubmitActionFusionTeamDeltaAndRouteState(t *testing.T) {
	if os.Getenv("KARSI_VERIFY_BIN") == "" {
		if absV, err := filepath.Abs("../../target/release/karsi-verify"); err == nil {
			t.Setenv("KARSI_VERIFY_BIN", absV)
		}
	}
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "karsi-root")
	devIdx := 2600 + int(lifecycleDevice.Add(1))

	harnessSh, specPath := writeLatencyShellAdapterSpec(t, dir, "compile error: syntax",
		`{"available":true,"cases":[{"case":1,"tensors":[{"name":"x","shape":[1024],"dtype":"float16","numel":1024}]},{"case":2,"tensors":[{"name":"x","shape":[4096],"dtype":"float16","numel":4096}]}]}`)

	ctrlPath := filepath.Join(dir, "base.c")
	ctrlSrc := "static const int latency_us = 100;\nint k(int a) { /* ANCHOR */ return a + latency_us; }\n"
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	cli := buildCLIForSearch(t)

	svc := &CampaignService{
		Root:      root,
		WorkerCmd: []string{cli, "campaign", "worker", "--root", root},
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					Cases:         []int{1, 2},
					TimingMode:    "warm",
					PairedProcs:   4,
					PairedSamples: 4,
					DeviceIndices: []int{devIdx},
					ArchSpec:      &verify.ArchSpec{Name: "gfx1100"},
				},
			}, []string{harnessSh, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
			cfg.Verifier = vc
			return cfg, func() {}, nil
		},
	}

	maxSubs := int64(12)
	_, err = svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "solpi-e2e",
		Baseline:       ctrlPath,
		Cases:          []int{1, 2},
		MaxSubmissions: &maxSubs,
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	campDir := filepath.Join(svc.Root, "solpi-e2e")
	if rs, ok := gateway.ReadRouteState(gateway.RouteStatePath(campDir)); !ok || rs.Phase != "explore" || rs.RecommendedTier != "strong" {
		t.Fatalf("expected initial explore/strong route_state.json, got %+v ok=%v", rs, ok)
	}

	wsA := filepath.Join(dir, "worker-a")
	wsB := filepath.Join(dir, "worker-b")
	if err := os.MkdirAll(wsA, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(wsB, 0o755); err != nil {
		t.Fatal(err)
	}
	fileA := filepath.Join(wsA, "kernel.c")
	fileB := filepath.Join(wsB, "kernel.c")

	// 1. Mismatched, no-op, in-place parent overwrite, or delimiter-unbalanced fused edit fails closed with 0 quota.
	if _, selfErr := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "solpi-e2e",
		Path:     ctrlPath,
		Parent:   "root",
		Purpose:  "quick",
		Edits:    []patch.EditOp{{Search: "latency_us = 100", Replace: "latency_us = 40"}},
	}); selfErr == nil {
		t.Fatalf("expected in-place overwrite of baseline/parent path to be refused")
	}
	if _, noopErr := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "solpi-e2e",
		Path:     fileA,
		Parent:   "root",
		Purpose:  "quick",
		Patch:    "note\n<<<<<<< SEARCH\nreturn a + latency_us;\n=======\nreturn a + latency_us;\n>>>>>>> REPLACE\n",
	}); noopErr == nil {
		t.Fatalf("expected no-op SEARCH/REPLACE fallback patch to be refused")
	}
	_, badErr := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "solpi-e2e",
		Path:     fileA,
		Parent:   "root",
		Purpose:  "quick",
		Edits:    []patch.EditOp{{Search: "/* NON_EXISTENT */", Replace: "/* FAST */"}},
	})
	if badErr == nil {
		t.Fatalf("expected mismatched fused edit to fail closed")
	}
	if _, stErr := os.Stat(fileA); !os.IsNotExist(stErr) {
		t.Fatalf("expected failed fused edit not to create dirty target file")
	}
	_, unbalErr := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "solpi-e2e",
		Path:     fileA,
		Parent:   "root",
		Purpose:  "quick",
		Edits:    []patch.EditOp{{Search: "return a + latency_us;", Replace: "return (a + latency_us;"}},
	})
	if unbalErr == nil {
		t.Fatalf("expected unbalanced fused edit to fail closed")
	}
	nv0, err := svc.Next(ctx, tools.CampaignNextArgs{Campaign: "solpi-e2e"})
	if err != nil {
		t.Fatal(err)
	}
	if used := nv0.(CampaignNextView).Budget.SubmissionsUsed; used != 0 {
		t.Fatalf("expected 0 quota charged on failed fused edits, got %d", used)
	}

	// 2. Worker A fuses edit + quick + auto_promote in ONE call without pre-creating fileA!
	waitSec := 30
	rawA, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "solpi-e2e",
		Path:        fileA,
		Parent:      "root",
		Purpose:     "quick",
		AutoPromote: true,
		WaitSeconds: &waitSec,
		Patch:       "METHOD row_vectorize\nHYPOTHESIS Vectorize row loads\n<<<<<<< SEARCH\nstatic const int latency_us = 100;\n=======\nstatic const int latency_us = 40;\n>>>>>>> REPLACE\n",
	})
	if err != nil {
		t.Fatalf("fused Submit + AutoPromote: %v", err)
	}
	repA := rawA.(SubmissionReply)
	if repA.FusedEdits != 1 || repA.AutoPromotedFrom == "" || repA.Purpose != "score" {
		t.Fatalf("expected fused quick auto-promoted to score with FusedEdits=1, got %+v", repA)
	}
	writtenA, _ := os.ReadFile(fileA)
	if !strings.Contains(string(writtenA), "latency_us = 40") {
		t.Fatalf("expected fileA atomically updated with latency_us = 40, got:\n%s", writtenA)
	}
	if repA.NextState == nil || repA.NextState.BestID == "" {
		t.Fatalf("expected Worker A promoted as new best, got %+v", repA.NextState)
	}

	// 3. Worker B submits a compile error via inline edits: receives piggybacked TeamBest from Worker A
	// AND updates route_state.json to routine_repair -> fast tier!
	rawB1, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "solpi-e2e",
		Path:        fileB,
		Parent:      "root",
		Purpose:     "quick",
		Family:      "bad_compile_probe",
		WaitSeconds: &waitSec,
		Edits:       []patch.EditOp{{Search: "/* ANCHOR */", Replace: "BROKEN_COMPILE"}},
	})
	if err != nil {
		t.Fatalf("Worker B submit: %v", err)
	}
	repB1 := rawB1.(SubmissionReply)
	if repB1.NextState == nil || len(repB1.NextState.TeamDelta) == 0 {
		t.Fatalf("expected Worker B to receive piggybacked TeamDelta from Worker A, got %+v", repB1.NextState)
	}
	joinedDelta := strings.Join(repB1.NextState.TeamDelta, "\n")
	if !strings.Contains(joinedDelta, "[TeamBest]") || !strings.Contains(joinedDelta, repA.NextState.BestID) {
		t.Fatalf("expected TeamDelta to carry Worker A new best %s, got:\n%s", repA.NextState.BestID, joinedDelta)
	}
	rsRepair, ok := gateway.ReadRouteState(gateway.RouteStatePath(campDir))
	if !ok || rsRepair.Phase != "routine_repair" || rsRepair.RecommendedTier != "fast" {
		t.Fatalf("expected single repair fail to route to routine_repair/fast, got %+v", rsRepair)
	}
	// Second consecutive repair failure (< MaxFailedRepairs=3) stays routine_repair/fast; third escalates to plateau_escape/strong.
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "solpi-e2e",
		Path:        fileB,
		Parent:      "root",
		Purpose:     "quick",
		Family:      "bad_compile_probe_2",
		WaitSeconds: &waitSec,
		Edits:       []patch.EditOp{{Search: "BROKEN_COMPILE", Replace: "BROKEN_COMPILE /* 2 */"}},
	}); err != nil {
		t.Fatalf("Worker B 2nd repair fail: %v", err)
	}
	if rs2, ok := gateway.ReadRouteState(gateway.RouteStatePath(campDir)); !ok || rs2.Phase != "routine_repair" || rs2.ConsecutiveRepairFails != 2 {
		t.Fatalf("expected 2nd repair fail (<3) to remain routine_repair, got %+v", rs2)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "solpi-e2e",
		Path:        fileB,
		Parent:      "root",
		Purpose:     "quick",
		Family:      "bad_compile_probe_3",
		WaitSeconds: &waitSec,
		Edits:       []patch.EditOp{{Search: "BROKEN_COMPILE /* 2 */", Replace: "BROKEN_COMPILE /* 3 */"}},
	}); err != nil {
		t.Fatalf("Worker B 3rd repair fail: %v", err)
	}
	if rs3, ok := gateway.ReadRouteState(gateway.RouteStatePath(campDir)); !ok || rs3.Phase != "plateau_escape" || rs3.RecommendedTier != "strong" || rs3.ConsecutiveRepairFails != 3 {
		t.Fatalf("expected 3rd repair fail (>=MaxFailedRepairs) to escalate to plateau_escape/strong, got %+v", rs3)
	}

	// 4. Worker A's next submission receives Worker B's [TeamGuard] anti-strategy!
	rawA2, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "solpi-e2e",
		Path:        fileA,
		Parent:      repA.NextState.BestID,
		Purpose:     "quick",
		Family:      "tail_tweak",
		WaitSeconds: &waitSec,
		Edits:       []patch.EditOp{{Search: "latency_us = 40", Replace: "latency_us = 50"}},
	})
	if err != nil {
		t.Fatalf("Worker A second submit: %v", err)
	}
	repA2 := rawA2.(SubmissionReply)
	if repA2.NextState == nil || !strings.Contains(strings.Join(repA2.NextState.TeamDelta, "\n"), "[TeamGuard]") {
		t.Fatalf("expected Worker A to receive Worker B [TeamGuard] delta, got %+v", repA2.NextState)
	}
}
