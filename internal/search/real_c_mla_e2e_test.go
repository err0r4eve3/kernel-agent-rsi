package search

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestRealCompiledCFlashMLAEndToEnd(t *testing.T) {
	t.Parallel()
	ccPath, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("cc not available on PATH")
	}
	tmp := t.TempDir()

	// Self-contained real compilable C MLA-style attention micro-kernel with --mode check & --mode bench.
	ctrlSrc := `#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#define UNROLL_D 1
#define USE_EXP2 0
#define SCALE_FIX 1

static void run_mla_kernel(int seq_kv, int d, const double* q, const double* k, double* out) {
    double scale = (SCALE_FIX ? 1.0 : 2.0) / sqrt((double)d);
    double m = -1e30;
    double l = 0.0;
    double acc = 0.0;
    int extra_passes = (UNROLL_D == 1 ? 16 : 1) * (USE_EXP2 ? 1 : 12);
    for (int p = 0; p < extra_passes; ++p) {
        m = -1e30;
        l = 0.0;
        acc = 0.0;
        for (int t = 0; t < seq_kv; ++t) {
            double dot = 0.0;
            for (int j = 0; j < d; ++j) dot += q[j] * k[t * d + j];
            double s = dot * scale;
            double nm = (s > m) ? s : m;
            double w_prev = USE_EXP2 ? exp2((m - nm) * 1.4426950408889634) : exp(m - nm);
            double w_cur  = USE_EXP2 ? exp2((s - nm) * 1.4426950408889634) : exp(s - nm);
            l = l * w_prev + w_cur;
            acc = acc * w_prev + w_cur * k[t * d];
            m = nm;
        }
    }
    *out = (l > 0.0) ? (acc / l) * (SCALE_FIX ? 1.0 : 2.0) : 0.0;
}

static void run_ref(int seq_kv, int d, const double* q, const double* k, double* out) {
    double scale = 1.0 / sqrt((double)d);
    double m = -1e30, l = 0.0, acc = 0.0;
    for (int t = 0; t < seq_kv; ++t) {
        double dot = 0.0;
        for (int j = 0; j < d; ++j) dot += q[j] * k[t * d + j];
        double s = dot * scale;
        double nm = (s > m) ? s : m;
        double wp = exp(m - nm), wc = exp(s - nm);
        l = l * wp + wc;
        acc = acc * wp + wc * k[t * d];
        m = nm;
    }
    *out = acc / l;
}

static double now_us(void) {
    struct timespec ts;
#ifdef CLOCK_THREAD_CPUTIME_ID
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

int main(int argc, char** argv) {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    const char* mode = "bench";
    int case_id = 1, samples = 3;
    long long flush_bytes = 1048576;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0) mode = argv[i+1];
        else if (strcmp(argv[i], "--case") == 0) case_id = atoi(argv[i+1]);
        else if (strcmp(argv[i], "--samples") == 0) samples = atoi(argv[i+1]);
        else if (strcmp(argv[i], "--flush-bytes") == 0) flush_bytes = atoll(argv[i+1]);
    }
    (void)flush_bytes;
    int seq_kv = (case_id == 1) ? 512 : 1024;
    int d = 16;
    double* q = (double*)malloc(sizeof(double) * d);
    double* k = (double*)malloc(sizeof(double) * seq_kv * d);
    for (int j = 0; j < d; ++j) q[j] = 0.1 * (j + 1);
    for (int i = 0; i < seq_kv * d; ++i) k[i] = sin(0.01 * i);

    if (strcmp(mode, "check") == 0) {
        double got = 0.0, want = 0.0;
        run_mla_kernel(seq_kv, d, q, k, &got);
        run_ref(seq_kv, d, q, k, &want);
        double err = fabs(got - want);
        free(q); free(k);
        if (err > 1e-6) {
            double ratio = (fabs(want) > 1e-12) ? (got / want) : 0.0;
            fprintf(stderr, "numerical mismatch: got=%.6f want=%.6f norm_ratio=%.4f\n", got, want, ratio);
            return 1;
        }
        return 0;
    }

    double warm = 0.0, w0 = now_us();
    while (now_us() - w0 < 6000.0) {
        run_mla_kernel(64, d, q, k, &warm);
    }
    printf("{\"samples_us\":[");
    for (int s = 0; s < samples; ++s) {
        double got = 0.0;
        double t0 = now_us();
        for (int rep = 0; rep < 2; ++rep) {
            run_mla_kernel(seq_kv, d, q, k, &got);
        }
        double t1 = now_us();
        if (s > 0) printf(",");
        printf("%.3f", (t1 - t0) + ((got + warm) * 1e-12));
    }
    printf("],\"pre_call_flushes\":%d}\n", samples);
    free(q); free(k);
    return 0;
}
`
	ctrlPath := filepath.Join(tmp, "parent_mla.c")
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	specPath := filepath.Join(tmp, "adapter-spec.json")
	spec := map[string]any{
		"compile_cmd":       []string{ccPath, "-O2", "{source}", "-lm", "-o", "{artifact}"},
		"check_cmd":         []string{"{artifact}", "--mode", "check", "--case", "{case}"},
		"bench_cmd":         []string{"{artifact}", "--mode", "bench", "--case", "{case}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}"},
		"structured_errors": true,
		"timeout_sec":       30,
	}
	sb, _ := json.MarshalIndent(spec, "", "  ")
	if err := os.WriteFile(specPath, sb, 0o644); err != nil {
		t.Fatal(err)
	}

	var mainTurn int32
	var sawCompileRepair, sawScaleRepair, sawThinkingDisabled bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rawBody, _ := io.ReadAll(r.Body)
		var reqObj map[string]any
		_ = json.Unmarshal(rawBody, &reqObj)
		bodyStr := string(rawBody)

		reply := func(content string, cached int) {
			w.Header().Set("Content-Type", "text/event-stream")
			fl, _ := w.(http.Flusher)
			b, _ := json.Marshal(map[string]any{
				"choices": []map[string]any{{"delta": map[string]any{"content": content}}},
				"usage":   map[string]any{"prompt_tokens": 800, "completion_tokens": 25, "cached_tokens": cached},
			})
			fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", b)
			if fl != nil {
				fl.Flush()
			}
		}

		if strings.Contains(bodyStr, "Repair Diagnostic") {
			if ctk, ok := reqObj["chat_template_kwargs"].(map[string]any); ok && ctk["enable_thinking"] == false {
				sawThinkingDisabled = true
			}
			// Check the actual Repair Diagnostic section (not the earlier brief history).
			diagSection := bodyStr[strings.Index(bodyStr, "Repair Diagnostic"):]
			if strings.Contains(diagSection, "CONSTANT_SCALE_ERROR") || strings.Contains(diagSection, "norm_ratio") {
				sawScaleRepair = true
				reply(`{"family":"scale-check","hypothesis":"fix scale factor","param_overrides":{"SCALE_FIX":"1","UNROLL_D":"4"}}`, 600)
				return
			}
			sawCompileRepair = true
			reply(`{"family":"compile-fix","hypothesis":"fix typo","param_overrides":{"UNROLL_D":"4"}}`, 600)
			return
		}

		turn := atomic.AddInt32(&mainTurn, 1)
		switch turn {
		case 1:
			// Turn 0: Real C compile error -> triggers real cc failure + non-blind repair.
			reply(`{"family":"compile-fix","hypothesis":"bad edit","edits":[{"search":"#define UNROLL_D 1","replace":"#define UNROLL_D 1\nint bad_fn(void) { return undefined_symbol_xyz; }"}]}`, 0)
		case 2:
			// Turn 1: Real numerical scale bug -> triggers check failure + CONSTANT_SCALE_ERROR diagnosis + repair.
			reply(`{"family":"scale-check","hypothesis":"scale bug","param_overrides":{"SCALE_FIX":"0"}}`, 600)
		default:
			// Turn 2: Orthogonal edit B (USE_EXP2=1) from base source -> triggers zero-LLM-turn crossover (UNROLL_D=4 ⊕ USE_EXP2=1).
			candB := strings.Replace(ctrlSrc, "#define USE_EXP2 0", "#define USE_EXP2 1", 1)
			payload, _ := json.Marshal(map[string]any{
				"family":           "exp2-fast",
				"hypothesis":       "switch exp to exp2",
				"candidate_source": candB,
			})
			reply(string(payload), 600)
		}
	}))
	defer srv.Close()

	cliBin := buildCLIForSearch(t)
	ar := &adapter.Runner{BridgeCmd: []string{cliBin, "adapter-cmd", "--spec", specPath}}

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
	_ = os.WriteFile(filepath.Join(kbDir, "mla.md"), []byte("# FlashMLA\nUse exp2 and unrolling for attention.\n"), 0o644)
	kbs, _ := kb.Load(kbDir)

	cus, peak, bw, lf := uint64(80), 100000.0, 2000.0, 2.0
	kvb := uint64(2)
	arch := &verify.ArchSpec{NumCUs: &cus, PeakGFLOPS: &peak, CopyBandwidthGBPS: &bw, LaunchFloorUs: &lf}

	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:  ctrlPath,
		Cases:        []int{1, 2},
		CaseFeatures: [][]float64{{1, 512}, {1, 1024}},
		CaseWorkloads: []verify.AttentionWorkloadSpec{
			{OpType: "flash_mla", Batch: 1, NumHeadsQ: 8, NumHeadsKV: 1, SeqQ: 1, SeqKV: 512, HeadDimQK: 576, HeadDimV: 512, DtypeBytes: 2, KVDtypeBytes: &kvb, MeasuredUs: 100},
			{OpType: "flash_mla", Batch: 1, NumHeadsQ: 8, NumHeadsKV: 1, SeqQ: 1, SeqKV: 1024, HeadDimQK: 576, HeadDimV: 512, DtypeBytes: 2, KVDtypeBytes: &kvb, MeasuredUs: 200},
		},
		Strategy:          StrategyHillClimb,
		DeviceIndices:     []int{1000 + int(lifecycleDevice.Add(1))},
		Budget:            3,
		MaxRepairAttempts: 2,
		DisableEarlyStop:  true,
		EnableCrossover:   true,
		EnableAutoRouter:  true,
		Proposer: &OpenAICompatProposer{
			BaseURL:                 srv.URL,
			Model:                   "mock-glm-5.3",
			AllowNoAPIKey:           true,
			Stream:                  true,
			DisableThinkingOnRepair: true,
			ChunkTimeout:            10 * time.Second,
		},
		Adapter:       ar,
		Verifier:      c,
		MemoryStore:   st,
		KBStore:       kbs,
		ArchSpec:      arch,
		OutputDir:     filepath.Join(tmp, "out"),
		SkipT0:        true,
		TimingMode:    "cold",
		FlushBytes:    1024 * 1024,
		PairedProcs:   5,
		PairedSamples: 3,
	})
	if err != nil {
		t.Fatalf("Real C FlashMLA E2E failed: %v", err)
	}
	if !sawCompileRepair || !sawScaleRepair || !sawThinkingDisabled {
		t.Fatalf("expected compile repair (%v), scale repair (%v), and thinking disabled on repair (%v)", sawCompileRepair, sawScaleRepair, sawThinkingDisabled)
	}
	if sum.RepairTries < 2 {
		t.Fatalf("expected >= 2 repairs, got %d", sum.RepairTries)
	}
	if sum.Telemetry.PrefixCacheHitPct <= 0 {
		t.Fatalf("expected PrefixCacheHitPct > 0, got %+v", sum.Telemetry)
	}
	if sum.Telemetry.CrossoverAttempts < 1 || sum.Telemetry.ZeroLLMEvals < 1 {
		t.Fatalf("expected zero-LLM-turn crossover attempt, got %+v", sum.Telemetry)
	}
	if !sum.Telemetry.RouterSynthesized || sum.Telemetry.RouterHeaderPath == "" {
		t.Fatalf("expected dispatch_router.h synthesized, got %+v", sum.Telemetry)
	}
	if vrep, verr := st.VerifyEpisodes(); verr != nil || !vrep.Passed {
		t.Fatalf("VerifyEpisodes failed: %+v err=%v", vrep, verr)
	}
	if sum.Best == nil || sum.Best.SpeedupPct <= 50.0 {
		t.Fatalf("expected strong real CPU speedup (>50%%) from UNROLL_D=4 + USE_EXP2=1, got best=%+v", sum.Best)
	}
}
