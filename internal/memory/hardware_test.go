package memory

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func openTestMemoryStore(t *testing.T) *Store {
	t.Helper()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = vc.Close() })
	st, err := Open(filepath.Join(t.TempDir(), ".karsi-memory"), vc)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return st
}

func TestHardwareFingerprintMatchAndStaleDrift(t *testing.T) {
	st := openTestMemoryStore(t)
	ep, err := st.AppendEpisode(EpisodeInput{
		ID:      "ep-hw-1",
		Kind:    "benchmark",
		Summary: "Day-0 probe run on mock GPU",
	})
	if err != nil {
		t.Fatal(err)
	}

	fp := EnvFingerprint{
		Hardware: HardwareFingerprint{
			Backend:    "maca",
			Vendor:     "MetaX",
			DeviceName: "Test-C600-Node",
			Arch:       "xcore1500",
			VRAMBytes:  64 * 1024 * 1024 * 1024,
		},
		Toolchain: ToolchainFingerprint{
			DriverVersion:   "2.29.0",
			Compiler:        "mxcc",
			CompilerVersion: "3.1.0",
			OffloadArch:     "xcore1500",
		},
	}

	profID := CanonicalProfileID(fp)
	if _, err := st.RecordHardwareMetric(profID, &fp, HardwareMetric{
		Key:       "topology.num_cus",
		Value:     104,
		Unit:      "count",
		Scope:     HardwareScopeHardware,
		Method:    "microbench",
		Status:    HardwareStatusVerified,
		EpisodeID: ep.ID,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := st.RecordHardwareMetric(profID, &fp, HardwareMetric{
		Key:       "ceiling.copy_bandwidth_gbps",
		Value:     1480.5,
		Unit:      "GB/s",
		Scope:     HardwareScopeToolchain,
		Method:    "microbench",
		Status:    HardwareStatusVerified,
		EpisodeID: ep.ID,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := st.RecordHardwareFinding(profID, &fp, HardwareFinding{
		Category:  "compiler",
		Summary:   "flag -fno-foo produces canonical identical MIR",
		Scope:     HardwareScopeToolchain,
		Status:    HardwareStatusVerified,
		EpisodeID: ep.ID,
	}); err != nil {
		t.Fatal(err)
	}

	// Exact match keeps toolchain facts verified.
	exact, ok, err := st.MatchHardwareProfile(fp)
	if err != nil || !ok {
		t.Fatalf("expected exact match, ok=%v err=%v", ok, err)
	}
	if exact.Metrics["ceiling.copy_bandwidth_gbps"].Status != HardwareStatusVerified {
		t.Fatalf("exact match should keep verified status, got %s", exact.Metrics["ceiling.copy_bandwidth_gbps"].Status)
	}
	if exact.ArchSpec == nil || exact.ArchSpec.NumCUs == nil || *exact.ArchSpec.NumCUs != 104 {
		t.Fatalf("expected synced ArchSpec.NumCUs=104, got %+v", exact.ArchSpec)
	}

	// Toolchain bump marks toolchain-scoped entries stale while keeping hardware-scoped verified.
	drifted := fp
	drifted.Toolchain.CompilerVersion = "3.2.0"
	got, ok, err := st.MatchHardwareProfile(drifted)
	if err != nil || !ok {
		t.Fatalf("expected hardware drift match, ok=%v err=%v", ok, err)
	}
	if got.Metrics["topology.num_cus"].Status != HardwareStatusVerified {
		t.Fatalf("hardware metric must remain verified, got %s", got.Metrics["topology.num_cus"].Status)
	}
	if got.Metrics["ceiling.copy_bandwidth_gbps"].Status != HardwareStatusStale {
		t.Fatalf("toolchain metric must become stale, got %s", got.Metrics["ceiling.copy_bandwidth_gbps"].Status)
	}
	if len(got.Findings) != 1 || got.Findings[0].Status != HardwareStatusStale {
		t.Fatalf("toolchain finding must become stale, got %+v", got.Findings)
	}
}

func TestHardwareProvenanceGateAndOverwriteProtection(t *testing.T) {
	st := openTestMemoryStore(t)
	if _, err := st.RecordHardwareMetric("p1", nil, HardwareMetric{
		Key:    "ceiling.copy_bandwidth_gbps",
		Value:  900,
		Status: HardwareStatusVerified,
		Method: "microbench",
	}); err == nil {
		t.Fatal("expected verified metric without episode_id to be rejected")
	}
	if _, err := st.RecordHardwareMetric("p1", nil, HardwareMetric{
		Key:       "ceiling.copy_bandwidth_gbps",
		Value:     900,
		Status:    HardwareStatusVerified,
		Method:    "microbench",
		EpisodeID: "does-not-exist",
	}); err == nil {
		t.Fatal("expected verified metric with unknown episode_id to be rejected")
	}

	// Datasheet seed is allowed without episode_id.
	if _, err := st.RecordHardwareMetric("p1", nil, HardwareMetric{
		Key:    "topology.warp_size",
		Value:  64,
		Status: HardwareStatusVerified,
		Method: "datasheet",
	}); err != nil {
		t.Fatalf("datasheet verified metric should succeed: %v", err)
	}
	// Tentative write must not overwrite verified metric.
	if _, err := st.RecordHardwareMetric("p1", nil, HardwareMetric{
		Key:    "topology.warp_size",
		Value:  32,
		Status: HardwareStatusTentative,
	}); err == nil {
		t.Fatal("expected tentative write overwriting verified metric to fail")
	}
}

func TestParseProbeOutputMergeArchSpecAndCompactSummary(t *testing.T) {
	raw := strings.Join([]string{
		"num_cus=96 warp_size=32 max_shared_mem_per_cu_bytes=65536",
		"l1_latency_cycles=28 cycles",
		"l2_latency_cycles=195 cycles",
		"hbm_latency_cycles=420 cycles",
		"copy_bandwidth_gbps=850.5 GB/s",
		"finding: LDS > 32 KiB drops occupancy from 2 CTA to 1 CTA",
	}, "\n")
	metrics, findings := ParseProbeOutput(raw)
	if len(metrics) != 7 {
		t.Fatalf("expected 7 metrics, got %d: %+v", len(metrics), metrics)
	}
	if len(findings) != 1 {
		t.Fatalf("expected 1 finding, got %d: %+v", len(findings), findings)
	}

	p := HardwareProfile{
		ID: "test-prof",
		Fingerprint: EnvFingerprint{
			Hardware: HardwareFingerprint{Backend: "rocm", DeviceName: "RX 7900 XTX", Arch: "gfx1100"},
		},
		Metrics: map[string]HardwareMetric{
			"topology.num_cus":            {Key: "topology.num_cus", Value: 96, Unit: "count", Status: HardwareStatusVerified, Method: "microbench"},
			"ceiling.copy_bandwidth_gbps": {Key: "ceiling.copy_bandwidth_gbps", Value: 850.5, Unit: "GB/s", Status: HardwareStatusVerified, Method: "microbench"},
			"latency.l2_cycles":           {Key: "latency.l2_cycles", Value: 195, Unit: "cycles", Status: HardwareStatusStale, Method: "microbench"},
			"ceiling.peak_gflops":         {Key: "ceiling.peak_gflops", Value: 999999, Unit: "GFLOPS", Status: HardwareStatusRefuted, Method: "manual"},
		},
		Findings: findings,
	}
	merged := p.MergeArchSpec(&verify.ArchSpec{Name: "custom", LaunchFloorUs: float64Ptr(12.0)})
	if merged.NumCUs == nil || *merged.NumCUs != 96 {
		t.Fatalf("expected merged NumCUs=96, got %+v", merged)
	}
	if merged.CopyBandwidthGBPS == nil || *merged.CopyBandwidthGBPS != 850.5 {
		t.Fatalf("expected merged CopyBandwidthGBPS=850.5, got %+v", merged)
	}
	if merged.PeakGFLOPS != nil {
		t.Fatalf("refuted metric must not merge into ArchSpec, got %+v", merged.PeakGFLOPS)
	}
	if merged.LaunchFloorUs == nil || *merged.LaunchFloorUs != 12.0 {
		t.Fatalf("base ArchSpec LaunchFloorUs should be preserved, got %+v", merged.LaunchFloorUs)
	}

	sum := p.CompactSummary(240)
	if len(sum) > 240 {
		t.Fatalf("CompactSummary exceeded cap: %d > 240", len(sum))
	}
	if strings.Contains(sum, "999999") {
		t.Fatalf("refuted metric leaked into CompactSummary: %s", sum)
	}
}

func TestPublicHardwareSeedExportAndRecall(t *testing.T) {
	st := openTestMemoryStore(t)
	pubDir := filepath.Join("..", "..", "hardware", "profiles")
	p, ok, err := st.GetHardwareProfile("rx7900xtx-gfx1100", pubDir)
	if err != nil || !ok {
		t.Fatalf("expected public seed rx7900xtx-gfx1100, ok=%v err=%v", ok, err)
	}
	if !p.Public || p.ArchSpec == nil || p.ArchSpec.NumCUs == nil || *p.ArchSpec.NumCUs != 96 {
		t.Fatalf("unexpected public seed profile: %+v", p)
	}

	// Save a profile with a secret in free text and export it: secret scrubbed, numbers preserved.
	fakeKey := "s" + "k-" + "1234567890abcdef1234567890"
	saved, err := st.SaveHardwareProfile(HardwareProfile{
		ID: "export-test",
		Fingerprint: EnvFingerprint{
			Hardware: HardwareFingerprint{Backend: "cuda", DeviceName: "TestGPU", Arch: "sm_90"},
		},
		Metrics: map[string]HardwareMetric{
			"ceiling.copy_bandwidth_gbps": {
				Key:    "ceiling.copy_bandwidth_gbps",
				Value:  3000.25,
				Unit:   "GB/s",
				Scope:  HardwareScopeToolchain,
				Method: "datasheet",
				Status: HardwareStatusVerified,
				Notes:  "measured with api_key=" + fakeKey,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if saved.Metrics["ceiling.copy_bandwidth_gbps"].Value != 3000.25 {
		t.Fatalf("numeric hardware metric should remain unredacted")
	}
	outPath := filepath.Join(t.TempDir(), "exported.json")
	if err := st.ExportHardwareProfile("export-test", outPath); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), fakeKey) {
		t.Fatalf("secret leaked into exported profile: %s", string(data))
	}
	if !strings.Contains(string(data), "3000.25") {
		t.Fatalf("real hardware number missing from exported profile: %s", string(data))
	}

	hits, err := st.Recall("TestGPU sm_90", 5)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, h := range hits {
		if h.Layer == "hardware" && h.ID == "export-test" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected hardware profile in Recall hits, got %+v", hits)
	}
}

func TestMatchHardwareProfileExact(t *testing.T) {
	st := openTestMemoryStore(t)
	pubDir := filepath.Join("..", "..", "hardware", "profiles")

	// 1. Public seed has RX 7900 XTX microarch details intact (including 64 MiB L2/Infinity Cache and parent dir discovery).
	parentHardwareDir := filepath.Join("..", "..", "hardware")
	p, err := st.MatchHardwareProfileExact(EnvFingerprint{
		Hardware: HardwareFingerprint{Arch: "gfx1100", DeviceName: "RX 7900 XTX"},
	}, parentHardwareDir)
	if err != nil {
		t.Fatalf("exact match from parent hardware dir failed: %v", err)
	}
	if p.ID != "rx7900xtx-gfx1100" {
		t.Fatalf("got ID %q, want rx7900xtx-gfx1100", p.ID)
	}
	mergedArch := p.MergeArchSpec(nil)
	if mergedArch.L2CacheBytes == nil || *mergedArch.L2CacheBytes != 100663296 {
		t.Fatalf("expected merged L2CacheBytes=100663296 (96 MiB Infinity Cache), got %+v", mergedArch.L2CacheBytes)
	}
	if got := p.Metrics["topology.vgpr_alloc_granule_wave32"].Value; got != 24 {
		t.Fatalf("expected vgpr_alloc_granule_wave32=24, got %v", got)
	}
	if got := p.Metrics["matrix.accum_vgpr_multiplier_vs_rdna4"].Value; got != 2 {
		t.Fatalf("expected accum_vgpr_multiplier_vs_rdna4=2, got %v", got)
	}
	if p.Metrics["ceiling.launch_floor_us"].Status != HardwareStatusStale {
		t.Fatalf("expected toolchain metric marked stale on drifted arch-only match, got %q", p.Metrics["ceiling.launch_floor_us"].Status)
	}

	// 2. Wrong product on same arch (W7900 vs RX 7900 XTX) MUST fail loudly.
	if _, err := st.MatchHardwareProfileExact(EnvFingerprint{
		Hardware: HardwareFingerprint{Arch: "gfx1100", DeviceName: "Radeon PRO W7900"},
	}, pubDir); err == nil {
		t.Fatalf("expected exact miss error for W7900 vs RX 7900 XTX")
	}

	// 3. Unknown arch MUST fail loudly and name available profiles.
	_, err = st.MatchHardwareProfileExact(EnvFingerprint{
		Hardware: HardwareFingerprint{Arch: "gfx942"},
	}, pubDir)
	if err == nil || !strings.Contains(err.Error(), "rx7900xtx-gfx1100") {
		t.Fatalf("expected fail-loud error listing available profiles, got %v", err)
	}

	// 4. MetaX C600-A (xcore1500) exact match returns empirical c600-xcore1500 profile with synced ArchSpec.
	c600, err := st.MatchHardwareProfileExact(EnvFingerprint{
		Hardware: HardwareFingerprint{Arch: "xcore1500", DeviceName: "MetaX C600-A"},
	}, pubDir)
	if err != nil {
		t.Fatalf("exact match for MetaX C600-A failed: %v", err)
	}
	if c600.ID != "c600-xcore1500" {
		t.Fatalf("got ID %q, want c600-xcore1500", c600.ID)
	}
	c600Arch := c600.MergeArchSpec(nil)
	if c600Arch.NumCUs == nil || *c600Arch.NumCUs != 32 ||
		c600Arch.WarpSize == nil || *c600Arch.WarpSize != 64 ||
		c600Arch.MaxSharedMemPerCUBytes == nil || *c600Arch.MaxSharedMemPerCUBytes != 131072 ||
		c600Arch.L2CacheBytes == nil || *c600Arch.L2CacheBytes != 2097152 ||
		c600Arch.PeakGFLOPS == nil || *c600Arch.PeakGFLOPS != 122420 ||
		c600Arch.CopyBandwidthGBPS == nil || *c600Arch.CopyBandwidthGBPS != 822.09 {
		t.Fatalf("unexpected C600-A merged ArchSpec: %+v", c600Arch)
	}
}

func TestTrackedRepoMemoryStoreIntegrity(t *testing.T) {
	repoMem := filepath.Join("..", "..", ".karsi", "memory")
	if _, err := os.Stat(filepath.Join(repoMem, "episodes", "episodes.jsonl")); err != nil {
		t.Fatalf("expected tracked .karsi/memory/episodes/episodes.jsonl in repo: %v", err)
	}
	// Copy tracked store files into TempDir so parallel tests never write cache/locks into the repo tree.
	tmpMem := filepath.Join(t.TempDir(), "memory")
	for _, sub := range []string{"episodes", "notes", "hardware", "evidence"} {
		srcDir := filepath.Join(repoMem, sub)
		entries, err := os.ReadDir(srcDir)
		if err != nil {
			t.Fatalf("readdir %s: %v", srcDir, err)
		}
		if err := os.MkdirAll(filepath.Join(tmpMem, sub), 0o755); err != nil {
			t.Fatal(err)
		}
		for _, e := range entries {
			if e.IsDir() || strings.HasSuffix(e.Name(), ".lock") {
				continue
			}
			b, err := os.ReadFile(filepath.Join(srcDir, e.Name()))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(tmpMem, sub, e.Name()), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = vc.Close() })
	st, err := Open(tmpMem, vc)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })

	vrep, err := st.VerifyEpisodes()
	if err != nil || !vrep.Passed || vrep.Total < 5 {
		t.Fatalf("VerifyEpisodes failed: rep=%+v err=%v", vrep, err)
	}
	knownIDs, err := st.KnownEpisodeIDs()
	if err != nil || len(knownIDs) < 5 {
		t.Fatalf("KnownEpisodeIDs expected >=5, got %v err=%v", knownIDs, err)
	}
	names, notes, err := st.ListNotes()
	if err != nil || len(names) < 4 {
		t.Fatalf("ListNotes expected >=4 clean notes, got %d err=%v", len(names), err)
	}
	if q := st.quarantined; len(q) != 0 {
		t.Fatalf("expected 0 quarantined notes, got %+v", q)
	}
	for _, name := range names {
		rep, err := vc.LintMemory(notes[name], verify.MemoryLintConfig{
			StrictSources:   true,
			KnownEpisodeIDs: knownIDs,
		})
		if err != nil || !rep.Passed || rep.ErrorCount != 0 || rep.WarningCount != 0 {
			t.Fatalf("tracked note %q failed strict memory lint: rep=%+v err=%v", name, rep, err)
		}
	}
	l0Raw, err := os.ReadFile(filepath.Join(repoMem, "index.md"))
	if err != nil {
		t.Fatalf("read tracked .karsi/memory/index.md: %v", err)
	}
	l0Rep, err := vc.LintMemory(string(l0Raw), verify.MemoryLintConfig{
		IsL0Index:         true,
		L0MaxLines:        DefaultL0Lines,
		L0MaxBytes:        DefaultL0Bytes,
		ExistingNoteFiles: names,
	})
	if err != nil || !l0Rep.Passed || l0Rep.ErrorCount != 0 {
		t.Fatalf("tracked L0 index.md failed lint: rep=%+v err=%v", l0Rep, err)
	}
	hits, err := st.Recall("MCPTI ExtensionFileLoader NUMA NVMe latency curve", 5)
	if err != nil || len(hits) == 0 {
		t.Fatalf("Recall on tracked memory store returned 0 hits: hits=%+v err=%v", hits, err)
	}
}

func TestMergeArchSpecPreservesNumL2Partitions(t *testing.T) {
	p := HardwareProfile{
		ArchSpec: &verify.ArchSpec{
			Name:            "mi300x",
			NumL2Partitions: uint64Ptr(8),
		},
	}
	merged := p.MergeArchSpec(nil)
	if merged.NumL2Partitions == nil || *merged.NumL2Partitions != 8 {
		t.Fatalf("expected NumL2Partitions=8 preserved by MergeArchSpec, got %v", merged.NumL2Partitions)
	}
}
