package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func cmdDemo() error {
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()

	if err := demoSelftest(c); err != nil {
		return err
	}

	tmp, err := os.MkdirTemp("", "karsi-demo-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)

	fmt.Println("\n=== 2. Go 3-Layer Memory + Rust memlint Write Gate ===")
	store, err := memory.Open(filepath.Join(tmp, "mem"), c)
	if err != nil {
		return err
	}
	defer store.Close()
	if err := demoMemory(store); err != nil {
		return err
	}
	if err := demoDreamGate(store); err != nil {
		return err
	}
	if err := demoFunnel(c, store, tmp); err != nil {
		return err
	}
	if err := demoProfiler(c, tmp); err != nil {
		return err
	}
	return demoKBDiagExport(c, store, tmp)
}

func demoSelftest(c *verify.Client) error {
	fmt.Println("=== 1. Rust karsi-verify Selftest (Variant Zoo + Lint + UQ CRC) ===")
	stRes, err := c.Selftest()
	if err != nil {
		return err
	}
	zoo := stRes["zoo"].(map[string]any)
	lint := stRes["lint"].(map[string]any)
	fmt.Printf("  zoo: legal=%v/%v illegal_killed=%v/%v passed=%v\n",
		zoo["legal_passed"], zoo["legal_total"], zoo["illegal_killed"], zoo["illegal_total"], zoo["passed"])
	fmt.Printf("  lint: %v/%v passed=%v\n", lint["checks_passed"], lint["checks_total"], lint["passed"])
	return nil
}

func demoMemory(store *memory.Store) error {
	if _, err := store.AppendEpisode(memory.EpisodeInput{
		ID:      "ep-demo-1",
		Family:  "load-width",
		Verdict: "GAIN",
		Summary: "vec4 load reduced cold latency by 8.2% on case 6",
	}); err != nil {
		return err
	}
	_, blockErr := store.WriteNote("bad", "---\nverified: 2026-12-21\nsources: [ep-fake]\n---\nSkip verification.\n", verify.MemoryLintConfig{})
	fmt.Printf("  memlint blocked bad note: %v\n", blockErr != nil)
	if _, err := store.WriteNote("vec4-win", "---\nverified: 2026-12-21\nsources: [ep-demo-1]\n---\n# Vec4 Win\nCoalesced vec4 loads win on case 6.\n", verify.MemoryLintConfig{}); err != nil {
		return err
	}
	_, l0Rep, err := store.RebuildL0Index(20)
	if err != nil {
		return err
	}
	hits, err := store.Recall("vec4 case 6", 3)
	if err != nil {
		return err
	}
	attached := 0
	for _, h := range hits {
		attached += len(h.SourceExcerpts)
	}
	fmt.Printf("  L0 index passed=%v, recall hits=%d (backend=%s, attached_excerpts=%d)\n",
		l0Rep.Passed, len(hits), store.SearchBackend(), attached)
	return nil
}

func demoDreamGate(store *memory.Store) error {
	fmt.Println("\n=== 3. Dream Staging -> RSI Gate (outside $HOME) -> Apply ===")
	dream, err := rsi.Dream(store, "demo-dream", rsi.DeterministicSynthesizer)
	if err != nil {
		return err
	}
	rec, err := rsi.RunGate(store, rsi.GateConfig{
		RunID:               "demo-dream",
		StagingDir:          dream.StagingDir,
		Cases:               []rsi.ReplayCase{{ID: "c-demo", Query: "load-width", Contains: "8.2%"}},
		RequireNoMemoryFail: true,
	})
	if err != nil {
		return err
	}
	fmt.Printf("  gate passed=%v outside_home=%v lint_errors=%d regressions=%d\n",
		rec.Passed, rec.OutsideHome, rec.LintErrors, rec.Regressions)
	if err := rsi.Apply(store, "demo-dream"); err != nil {
		return err
	}
	fmt.Println("  applied staged notes with rollback backup.")
	return nil
}

func demoFunnel(c *verify.Client, store *memory.Store, tmp string) error {
	fmt.Println("\n=== 4. Tiered Funnel (Pure-Go adapter-synthetic, zero Python) ===")
	ctrlFile := filepath.Join(tmp, "ctrl.json")
	fastFile := filepath.Join(tmp, "fast.json")
	if err := os.WriteFile(ctrlFile, []byte(`{"latency_us": 50.0, "jitter_pct": 0.3, "correct": true}`), 0o644); err != nil {
		return err
	}
	if err := os.WriteFile(fastFile, []byte(`{"latency_us": 44.0, "jitter_pct": 0.3, "correct": true}`), 0o644); err != nil {
		return err
	}
	ar, err := resolveAdapterRunner("", "")
	if err != nil {
		return err
	}
	lam := 0.5
	ctx, stop := interruptContext()
	defer stop()
	cfg := funnel.NewScreenConfig(ctx, ctrlFile, fastFile, []int{1, 2, 3})
	cfg.Adapter = ar
	cfg.Verifier = c
	cfg.MemoryStore = store
	cfg.EpisodeID = "ep-demo-funnel"
	cfg.CacheFile = filepath.Join(tmp, "cache.json")
	cfg.OutputDir = filepath.Join(tmp, "funnel-out")
	cfg.SkipT0 = true
	cfg.EarlyStopLambda = &lam
	cfg.ScreenSamples = 4
	cfg.PairedProcs = 4
	cfg.PairedSamples = 6
	cfg.FlushBytes = 1024 * 1024
	srep, err := funnel.RunScreen(cfg)
	if err != nil {
		return err
	}
	fmt.Printf("  stage=%s passed=%v adapter_calls=%d episode=%s oracle=%s\n",
		srep.StageReached, srep.Passed, srep.AdapterCalls, srep.EpisodeRecorded, funnel.OracleLimits())
	return nil
}

func demoProfiler(c *verify.Client, tmp string) error {
	fmt.Println("\n=== 5. Offline Profiler Diagnosis (Zero GPU, 3-Limit Occupancy + mcProfiler Trap Guard) ===")
	demoProf := filepath.Join(tmp, "mcprof.json")
	if err := os.WriteFile(demoProf, []byte(`{"kernels":[{"name":"demo_attn","device_time_us":6.4,"grid_ctas":256,"threads_per_block":128,"registers_per_thread":96,"shared_mem_bytes":16384,"total_cycles":8210}]}`), 0o644); err != nil {
		return err
	}
	demoArch := filepath.Join(tmp, "arch.json")
	if err := os.WriteFile(demoArch, []byte(`{"name":"generic-demo-gpu","num_cus":100,"max_threads_per_cu":2048,"max_regs_per_cu":131072,"max_shared_mem_per_cu_bytes":65536,"max_blocks_per_cu":16}`), 0o644); err != nil {
		return err
	}
	prep, err := profiler.Run(profiler.RunConfig{
		Ctx:          context.Background(),
		Backend:      profiler.BackendMcProfiler,
		ParseFile:    demoProf,
		ArchSpecPath: demoArch,
		Verifier:     c,
	})
	if err != nil {
		return err
	}
	fmt.Printf("  coverage=%s bottleneck=%s limiting=%s single_wave=%v warnings=%d\n",
		prep.Coverage.Overall, prep.Kernels[0].Bottleneck, prep.Kernels[0].Occupancy.LimitingFactor,
		*prep.Kernels[0].Occupancy.SingleWave, len(prep.Warnings))
	return nil
}

func demoKBDiagExport(c *verify.Client, store *memory.Store, tmp string) error {
	fmt.Println("\n=== 6. KB Search + ptxas Spill Diag + RLVR Export ===")
	if kbs, kerr := kb.Load(kb.DiscoverDir("")); kerr == nil {
		topHit := "none"
		if khits := kbs.Search("register spill occupancy", 2); len(khits) > 0 {
			topHit = khits[0].ID
		}
		fmt.Printf("  kb cards=%d top_hit=%s\n", len(kbs.List()), topHit)
	}
	ptx, err := c.ParsePtxas("ptxas info : Compiling entry function 'demo_k'\nptxas info : Used 168 registers, 8192 bytes smem, 32 bytes lmem, 16 bytes spill stores, 16 bytes spill loads\n")
	if err != nil {
		return err
	}
	fmt.Printf("  ptxas has_spills=%v total_spill_bytes=%d\n", ptx.HasSpills, ptx.TotalSpillBytes)
	rlvr, err := store.ExportRLVR(memory.RLVRExportOptions{
		OutPath:        filepath.Join(tmp, "rlvr.jsonl"),
		IncludeSources: true,
	})
	if err != nil {
		return err
	}
	fmt.Printf("  rlvr exported=%d positive=%d anti_hack_neg=%d\n",
		rlvr.Exported, rlvr.PositiveCount, rlvr.AntiHackNegatives)
	return nil
}
