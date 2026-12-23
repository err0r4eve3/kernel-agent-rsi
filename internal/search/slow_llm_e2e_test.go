package search

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func writeMultiShapeMockAdapter(t *testing.T) string {
	t.Helper()
	// Pure sh + awk/sed synthetic FlashMLA adapter: zero Python, deterministic per-case latency.
	script := `#!/bin/sh
action="$1"
shift
src=""
case_id="1"
samples="4"
cache_dir=""
flush_bytes="1048576"
while [ $# -gt 0 ]; do
  case "$1" in
    --source) src="$2"; shift 2;;
    --case) case_id="$2"; shift 2;;
    --samples) samples="$2"; shift 2;;
    --cache-dir) cache_dir="$2"; shift 2;;
    --flush-bytes) flush_bytes="$2"; shift 2;;
    *) shift;;
  esac
done
if [ -z "$cache_dir" ]; then cache_dir="/tmp/karsi-e2e-cache"; fi
mkdir -p "$cache_dir"
sha=$(shasum -a 256 "$src" | awk '{print $1}')
sig="sig-$(echo "$sha" | cut -c1-12)-c${case_id}"
val_for() {
  key="$1"
  def="$2"
  v=$(sed -n "s/.*${key}[[:space:]]*=[[:space:]]*\([0-9.]*\).*/\1/p" "$src" | head -n1)
  if [ -z "$v" ]; then echo "$def"; else echo "$v"; fi
}
base_lat=$(val_for "BASE_LAT" "50.0")
if [ "$case_id" -le 2 ]; then
  lat=$(val_for "DECODE_LAT" "$base_lat")
else
  lat=$(val_for "PREFILL_LAT" "$base_lat")
fi
if [ "$action" = "preflight" ]; then
  printf '{"source_sha256":"%s","native_signature":"%s","correct":true,"cache_dir":"%s"}\n' "$sha" "$sig" "$cache_dir"
  exit 0
fi
arr=""
i=0
while [ $i -lt "$samples" ]; do
  if [ $i -gt 0 ]; then arr="${arr},"; fi
  arr="${arr}${lat}"
  i=$((i+1))
done
printf '{"source_sha256":"%s","native_signature":"%s","correct":true,"samples_us":[%s],"median_us":%s,"cold_protocol":{"schema":"kernel-agent-rsi-cold/v1","flush_bytes":%s,"samples":%s,"pre_call_flushes":%s,"aggregation":"median"},"environment_protocol":{"schema":"kernel-agent-rsi-env/v1","backend":"noop","before_percent":0,"after_percent":0},"cache_dir":"%s"}\n' \
  "$sha" "$sig" "$arr" "$lat" "$flush_bytes" "$samples" "$samples" "$cache_dir"
`
	p := filepath.Join(t.TempDir(), "multishape_adapter.sh")
	if err := os.WriteFile(p, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func emitSSE(w http.ResponseWriter, reasoning, content string) {
	w.Header().Set("Content-Type", "text/event-stream")
	fl, _ := w.(http.Flusher)
	if reasoning != "" {
		b, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{{"delta": map[string]any{"reasoning_content": reasoning}}},
		})
		fmt.Fprintf(w, "data: %s\n\n", b)
		if fl != nil {
			fl.Flush()
		}
		time.Sleep(15 * time.Millisecond)
	}
	// Stream content in small chunks simulating slow self-hosted token decode.
	step := 32
	for i := 0; i < len(content); i += step {
		end := i + step
		if end > len(content) {
			end = len(content)
		}
		b, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{{"delta": map[string]any{"content": content[i:end]}}},
		})
		fmt.Fprintf(w, "data: %s\n\n", b)
		if fl != nil {
			fl.Flush()
		}
		time.Sleep(8 * time.Millisecond)
	}
	fmt.Fprintf(w, "data: [DONE]\n\n")
	if fl != nil {
		fl.Flush()
	}
}

func TestSlowLLMAsyncE2EFlashMLAPortfolioAndRouter(t *testing.T) {
	t.Parallel()
	var genNum int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var bodyBuf strings.Builder
		buf := make([]byte, 4096)
		for {
			n, err := r.Body.Read(buf)
			if n > 0 {
				bodyBuf.Write(buf[:n])
			}
			if err != nil {
				break
			}
		}
		reqBody := bodyBuf.String()
		if strings.Contains(reqBody, "Repair Diagnostic") {
			// Deterministic Bounded Reflector repair response.
			emitSSE(w, "Fixing missing closing brace.", `{"family":"split-kv","hypothesis":"repaired","edits":[{"search":"// DECODE_LAT = 50.0","replace":"// DECODE_LAT = 46.0"}]}`)
			return
		}
		n := atomic.AddInt32(&genNum, 1)
		switch n {
		case 1:
			// Turn 0: intentionally broken delimiter syntax to trigger Bounded Reflector.
			emitSSE(w, "Considering split-kv tweak...", `<think>draft</think>{"family":"split-kv","hypothesis":"broken edit","edits":[{"search":"// DECODE_LAT = 50.0","replace":"// DECODE_LAT = 46.0\nvoid broken() {"}]}`)
		case 2:
			// Turn 1: batch of 2 mixed-effects specialists (decode winner vs prefill winner).
			emitSSE(w, "Specializing decode vs prefill shapes.", `{"proposals":[
				{"family":"decode-splitkv","target_cases":[1,2],"hypothesis":"decode specialist","edits":[{"search":"// DECODE_LAT = 50.0","replace":"// DECODE_LAT = 28.0"},{"search":"// PREFILL_LAT = 50.0","replace":"// PREFILL_LAT = 65.0"}]},
				{"family":"prefill-mma","target_cases":[3,4],"hypothesis":"prefill specialist","edits":[{"search":"// DECODE_LAT = 50.0","replace":"// DECODE_LAT = 65.0"},{"search":"// PREFILL_LAT = 50.0","replace":"// PREFILL_LAT = 25.0"}]}
			]}`)
		default:
			// Turn 2: structural patch + zero-LLM-turn hardware-pruned multi-fidelity autotune.
			emitSSE(w, "Exploring thread counts via autotune.", `{"family":"tiling","hypothesis":"sweep threads","param_overrides":{"THREADS_PER_BLOCK":"256"},"tune_space":{"params":{"THREADS_PER_BLOCK":["100","128","256","4096"]},"strategy":"grid","threads_param":"THREADS_PER_BLOCK"}}`)
		}
	}))
	defer srv.Close()

	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "parent_mla.cu")
	ctrlSrc := `#define THREADS_PER_BLOCK 128
// BASE_LAT = 50.0
// DECODE_LAT = 50.0
// PREFILL_LAT = 50.0
__global__ void mla_k() { int t = THREADS_PER_BLOCK; }
`
	if err := os.WriteFile(ctrl, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	st, err := memory.Open(filepath.Join(tmp, "mem"), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	kbDir := filepath.Join(tmp, "kb")
	_ = os.MkdirAll(kbDir, 0o755)
	_ = os.WriteFile(filepath.Join(kbDir, "mla.md"), []byte("# FlashMLA\nUse split-kv for decode and larger tiles for prefill.\n"), 0o644)
	kbs, _ := kb.Load(kbDir)

	adapterScript := writeMultiShapeMockAdapter(t)
	ar := &adapter.Runner{BridgeCmd: []string{adapterScript}}
	warp := uint64(32)
	maxT := uint64(2048)
	stateFile := filepath.Join(tmp, "state", "archive.json")

	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:       ctrl,
		Cases:             []int{1, 2, 3, 4},
		CaseFeatures:      [][]float64{{1, 4096}, {1, 32768}, {32, 4096}, {64, 32768}},
		Strategy:          StrategyMAPElites,
		Budget:            3,
		BatchSize:         2,
		PrefetchDepth:     1,
		MaxRepairAttempts: 2,
		Proposer: &OpenAICompatProposer{
			BaseURL:       srv.URL,
			Model:         "mock-slow-glm",
			AllowNoAPIKey: true,
			Stream:        true,
			ChunkTimeout:  5 * time.Second,
		},
		Adapter:           ar,
		Verifier:          c,
		MemoryStore:       st,
		KBStore:           kbs,
		ArchSpec:          &verify.ArchSpec{WarpSize: &warp, MaxThreadsPerCU: &maxT},
		MultiFidelityTune: true,
		PromoteTopK:       1,
		RSIDreamInterval:  2,
		EnableAutoRouter:  true,
		StateFile:         stateFile,
		OutputDir:         filepath.Join(tmp, "out"),
		SkipT0:            true,
		DeviceIndices:     []int{1000 + int(lifecycleDevice.Add(1))},
		TimingMode:        "cold",
		FlushBytes:        1024 * 1024,
		PairedProcs:       3,
		PairedSamples:     3,
	})
	if err != nil {
		t.Fatalf("RunOptimize E2E failed: %v", err)
	}
	if sum.RepairTries < 1 {
		t.Fatalf("expected Bounded Reflector repair try >= 1, got %d", sum.RepairTries)
	}
	if sum.TuneReport == nil || sum.TuneReport.PrunedStatic < 2 {
		t.Fatalf("expected static hardware pruning >= 2 (100 and 4096), got %+v", sum.TuneReport)
	}
	// With exact-1-step prefetch (cap=PrefetchDepth-1), it02 sees it00-r1 instead of stale root,
	// so autotune verifies the winner at T2 and skips the redundant outer T2 eval (5/4 = 1.25).
	if sum.Telemetry.EvaluationsPerLLMCall < 1.25 {
		t.Fatalf("expected >= 1.25 evaluations per slow LLM call, got %.2f (calls=%d evals=%d)",
			sum.Telemetry.EvaluationsPerLLMCall, sum.Telemetry.LLMCalls, sum.Telemetry.CandidatesEvaluated)
	}
	if sum.Portfolio.PortfolioSpeedup < 1.5 {
		t.Fatalf("expected portfolio speedup >= 1.5x, got %.3fx", sum.Portfolio.PortfolioSpeedup)
	}
	if sum.Portfolio.PortfolioTotalUs >= sum.Portfolio.BestSingleTotalUs {
		t.Fatalf("expected specialist portfolio (%.2f) to beat best single (%.2f)",
			sum.Portfolio.PortfolioTotalUs, sum.Portfolio.BestSingleTotalUs)
	}
	if sum.Dispatch == nil || !sum.Telemetry.RouterSynthesized {
		t.Fatalf("expected dispatch router synthesized, got %+v", sum.Telemetry)
	}
	hb, herr := os.ReadFile(sum.Telemetry.RouterHeaderPath)
	if herr != nil || !strings.Contains(string(hb), "karsi_select_variant") {
		t.Fatalf("expected valid dispatch_router.h, err=%v", herr)
	}

	// Real C compiler parity test: compile generated dispatch_router.h with -Wall -Wextra -Werror
	// and assert 100% agreement with Rust route_select on all training shapes + OOB fallback.
	if ccPath, err := exec.LookPath("cc"); err == nil {
		rmapBytes, _ := json.Marshal(sum.Dispatch.Router)
		var rmap map[string]any
		_ = json.Unmarshal(rmapBytes, &rmap)

		harnessSrc := filepath.Join(tmp, "router_parity.c")
		harnessBin := filepath.Join(tmp, "router_parity")
		cCode := fmt.Sprintf(`#include <stdio.h>
#include %q
int main(void) {
  double pts[5][2] = {
    {1.0, 4096.0},
    {1.0, 32768.0},
    {32.0, 4096.0},
    {64.0, 32768.0},
    {256.0, 131072.0}
  };
  for (int i = 0; i < 4; ++i) printf("%%d\n", karsi_select_variant(pts[i], 1));
  printf("%%d\n", karsi_select_variant(pts[4], 0));
  return 0;
}
`, sum.Telemetry.RouterHeaderPath)
		if err := os.WriteFile(harnessSrc, []byte(cCode), 0o644); err != nil {
			t.Fatal(err)
		}
		if out, err := exec.Command(ccPath, "-Wall", "-Wextra", "-Werror", harnessSrc, "-lm", "-o", harnessBin).CombinedOutput(); err != nil {
			t.Fatalf("dispatch_router.h failed cc -Wall -Wextra -Werror: %v\n%s", err, string(out))
		}
		runOut, err := exec.Command(harnessBin).Output()
		if err != nil {
			t.Fatalf("router_parity exec failed: %v", err)
		}
		gotLines := strings.Split(strings.TrimSpace(string(runOut)), "\n")
		if len(gotLines) != 5 {
			t.Fatalf("expected 5 parity outputs, got %v", gotLines)
		}
		testPts := [][]float64{{1, 4096}, {1, 32768}, {32, 4096}, {64, 32768}, {256, 131072}}
		for i := 0; i < 5; i++ {
			extrap := i < 4
			want, werr := c.SelectRouter(rmap, testPts[i], extrap)
			if werr != nil {
				t.Fatalf("SelectRouter[%d]: %v", i, werr)
			}
			got, gerr := strconv.Atoi(strings.TrimSpace(gotLines[i]))
			if gerr != nil || got != want {
				t.Fatalf("C header vs Rust route_select mismatch at pt %d (%v): C=%s Rust=%d", i, testPts[i], gotLines[i], want)
			}
		}
	}

	// Verify checkpoint reload preserves PerCaseBest specialists.
	reloaded, err := LoadArchive(stateFile)
	if err != nil {
		t.Fatalf("LoadArchive: %v", err)
	}
	if len(reloaded.PerCaseBest) < 4 {
		t.Fatalf("expected 4 per-case specialists reloaded, got %d", len(reloaded.PerCaseBest))
	}

	// Verify L2 ledger integrity.
	vrep, err := st.VerifyEpisodes()
	if err != nil || !vrep.Passed {
		t.Fatalf("VerifyEpisodes failed: %+v err=%v", vrep, err)
	}

	// Verify explicit RSI dream -> gate (outside $HOME) -> apply flow works cleanly on accumulated episodes.
	dr, err := rsi.Dream(st, "e2e-v06", rsi.DeterministicSynthesizer)
	if err != nil {
		t.Fatalf("rsi.Dream: %v", err)
	}
	gr, err := rsi.RunGate(st, rsi.GateConfig{RunID: "e2e-v06", StagingDir: dr.StagingDir})
	if err != nil || !gr.Passed || !gr.OutsideHome {
		t.Fatalf("rsi.RunGate failed: %+v err=%v", gr, err)
	}
	if err := rsi.Apply(st, "e2e-v06"); err != nil {
		t.Fatalf("rsi.Apply: %v", err)
	}
}
