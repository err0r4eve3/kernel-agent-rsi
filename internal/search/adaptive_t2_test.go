package search

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Each turn makes the kernel >20% faster, which AdaptiveT2 answers by running fewer pairs.
// With AdaptiveT2 off, no candidate may skip pairs, including children of an accepted candidate.
func TestAdaptiveT2FollowsConfigUnderLongHorizon(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIForSearch(t)
	for _, adaptive := range []bool{false, true} {
		t.Run(fmt.Sprintf("adaptive=%t", adaptive), func(t *testing.T) {
			tmp := t.TempDir()
			ctrl := filepath.Join(tmp, "ctrl.txt")
			if err := os.WriteFile(ctrl, []byte("ctrl kernel\nLAT 100\n"), 0o644); err != nil {
				t.Fatal(err)
			}
			sb, _ := json.Marshal(adapter.CmdAdapterSpec{
				CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
				BenchCmd:   []string{"/bin/sh", "-c", "L=$(awk '/LAT/{print $2}' \"$1\"); printf '{\"samples_us\":[%s.0,%s.1,%s.2,%s.0],\"pre_call_flushes\":4}\\n' $L $L $L $L", "sh", "{source}"},
			})
			specPath := filepath.Join(tmp, "spec.json")
			if err := os.WriteFile(specPath, sb, 0o644); err != nil {
				t.Fatal(err)
			}
			lat := 100
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				content := fmt.Sprintf(`{"hypothesis":"h","family":"f","edits":[{"search":"LAT %d","replace":"LAT %d"}]}`, lat, lat-30)
				lat -= 30
				_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]any{"content": content}, "finish_reason": "stop"}}})
			}))
			defer srv.Close()
			sum, err := RunOptimize(context.Background(), OptimizeConfig{
				ControlPath: ctrl, Cases: []int{6}, Strategy: StrategyHillClimb, Budget: 2, MaxRepairAttempts: 1,
				Proposer: &OpenAICompatProposer{BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true}, Verifier: c,
				Adapter:   &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}},
				OutputDir: filepath.Join(tmp, "opt"), SkipT0: true, PairedProcs: 4, PairedSamples: 4,
				TimingMode: "warm", DisableEarlyStop: true, SkipChampionConfirm: true,
				EnableLongHorizon: true, AdaptiveT2: adaptive,
			})
			if err != nil {
				t.Fatal(err)
			}
			if sum.Best == nil || sum.Best.ParentID == "root" {
				t.Fatalf("no accepted child of a candidate; test proves nothing: %+v", sum.Best)
			}
			if saved := sum.Telemetry.T2ProcsSaved > 0; saved != adaptive {
				t.Errorf("T2ProcsSaved=%d with AdaptiveT2=%t", sum.Telemetry.T2ProcsSaved, adaptive)
			}
		})
	}
}
