package memory

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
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
	if len(findings) != 1 || !strings.Contains(findings[0].Summary, "LDS > 32 KiB") {
		t.Fatalf("expected 1 LDS finding, got %d: %+v", len(findings), findings)
	}
	parsedByKey := make(map[string]HardwareMetric, len(metrics))
	for _, m := range metrics {
		parsedByKey[m.Key] = m
	}
	wantMetrics := map[string]float64{
		"topology.num_cus":                     96,
		"topology.warp_size":                   32,
		"topology.max_shared_mem_per_cu_bytes": 65536,
		"latency.vl1_cycles":                   28,
		"latency.l2_cycles":                    195,
		"latency.hbm_cycles":                   420,
		"ceiling.copy_bandwidth_gbps":          850.5,
	}
	for k, wantVal := range wantMetrics {
		got, ok := parsedByKey[k]
		if !ok {
			t.Fatalf("ParseProbeOutput missing expected key %q in %+v", k, parsedByKey)
		}
		if got.Value != wantVal {
			t.Fatalf("ParseProbeOutput[%q]=%v want %v", k, got.Value, wantVal)
		}
	}

	// Build profile directly from parsed metrics so MergeArchSpec validates ParseProbeOutput key mapping.
	if l2, ok := parsedByKey["latency.l2_cycles"]; ok {
		l2.Status = HardwareStatusStale
		parsedByKey["latency.l2_cycles"] = l2
	}
	parsedByKey["ceiling.peak_gflops"] = HardwareMetric{
		Key: "ceiling.peak_gflops", Value: 999999, Unit: "GFLOPS", Status: HardwareStatusRefuted, Method: "manual",
	}
	p := HardwareProfile{
		ID: "test-prof",
		Fingerprint: EnvFingerprint{
			Hardware: HardwareFingerprint{Backend: "rocm", DeviceName: "RX 7900 XTX", Arch: "gfx1100"},
		},
		Metrics:  parsedByKey,
		Findings: findings,
	}
	merged := p.MergeArchSpec(&verify.ArchSpec{Name: "custom", LaunchFloorUs: float64Ptr(12.0)})
	if merged.NumCUs == nil || *merged.NumCUs != 96 {
		t.Fatalf("expected merged NumCUs=96, got %+v", merged)
	}
	if merged.WarpSize == nil || *merged.WarpSize != 32 {
		t.Fatalf("expected merged WarpSize=32, got %+v", merged)
	}
	if merged.MaxSharedMemPerCUBytes == nil || *merged.MaxSharedMemPerCUBytes != 65536 {
		t.Fatalf("expected merged MaxSharedMemPerCUBytes=65536, got %+v", merged)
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
	if strings.TrimSpace(sum) == "" {
		t.Fatal("CompactSummary must not be empty")
	}
	if len(sum) > 240 {
		t.Fatalf("CompactSummary exceeded cap: %d > 240", len(sum))
	}
	if !strings.Contains(sum, "RX 7900 XTX") || !strings.Contains(sum, "gfx1100") {
		t.Fatalf("CompactSummary missing hardware identity: %s", sum)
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
	// .karsi/ is strictly a pure runtime root (zero tracked repository files); static hardware & KB facts live in hardware/ and kb/.
	kbStore, err := kb.Load(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatalf("load repo kb: %v", err)
	}
	kbHits := kbStore.SearchWithOptions("MCPTI ExtensionFileLoader NUMA NVMe latency curve", kb.SearchOptions{Limit: 5})
	if len(kbHits) == 0 {
		t.Fatalf("expected migrated C600/Hygon hardware & calibration cards in kb/, got 0 hits")
	}

	runtimeRoot := filepath.Join(t.TempDir(), ".karsi")
	tmpMem := store.MemoryDir(runtimeRoot)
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

	// Verify runtime topology routing: <root>/memory routes BM25 index cache to <root>/index/memory and local hardware to <root>/hardware.
	if _, err := os.Stat(store.MemoryIndexCacheDir(runtimeRoot)); err != nil {
		t.Fatalf("expected centralized index dir %s: %v", store.MemoryIndexCacheDir(runtimeRoot), err)
	}
	if _, err := os.Stat(store.RuntimeHardwareDir(runtimeRoot)); err != nil {
		t.Fatalf("expected runtime hardware dir %s: %v", store.RuntimeHardwareDir(runtimeRoot), err)
	}

	ep, err := st.AppendEpisode(EpisodeInput{
		ID:      "ep-topology-seed-1",
		Kind:    "experiment",
		Verdict: "GAIN",
		Summary: "Verified NVMe WAL placement and MCPTI domain_c counter diagnosis",
	})
	if err != nil {
		t.Fatalf("AppendEpisode: %v", err)
	}
	noteBody := "---\nid: note-topology-seed\nverified: 2026-12-29\nsources:\n  - " + ep.ID + "\n---\n# Runtime Memory Seed\n\n- Keep SQLite WAL and hot indexes on local NVMe storage.\n"
	if err := os.WriteFile(filepath.Join(tmpMem, "notes", "note-topology-seed.md"), []byte(noteBody), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := st.SyncNotes(); err != nil {
		t.Fatalf("SyncNotes: %v", err)
	}
	vrep, err := st.VerifyEpisodes()
	if err != nil || !vrep.Passed || vrep.Total != 1 {
		t.Fatalf("VerifyEpisodes failed: rep=%+v err=%v", vrep, err)
	}
	hits, err := st.Recall("NVMe WAL SQLite indexes", 5)
	if err != nil || len(hits) == 0 {
		t.Fatalf("Recall on runtime memory store returned 0 hits: hits=%+v err=%v", hits, err)
	}
	if _, err := os.Stat(filepath.Join(store.MemoryIndexCacheDir(runtimeRoot), "bm25-index.json")); err != nil {
		t.Fatalf("expected bm25-index.json under centralized .karsi/index/memory: %v", err)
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

func TestHardwareStaleRefutedClearsArchSpecAndCorruptProfileErrors(t *testing.T) {
	st := openTestMemoryStore(t)
	if _, err := st.AppendEpisode(EpisodeInput{ID: "ep-hw-1", Family: "hardware", Verdict: "GAIN", Summary: "probe"}); err != nil {
		t.Fatal(err)
	}
	fp := EnvFingerprint{
		Hardware:  HardwareFingerprint{Backend: "cuda", Vendor: "NVIDIA", DeviceName: "RTX 4090", Arch: "sm_89"},
		Toolchain: ToolchainFingerprint{Compiler: "nvcc", CompilerVersion: "12.4", OffloadArch: "sm_89"},
	}
	p, err := st.RecordHardwareMetric("", &fp, HardwareMetric{
		Key: "ceiling.peak_gflops", Value: 82500, Unit: "GFLOP/s", Scope: HardwareScopeToolchain,
		Status: HardwareStatusVerified, EpisodeID: "ep-hw-1",
	})
	if err != nil {
		t.Fatal(err)
	}
	if p.ArchSpec == nil || p.ArchSpec.PeakGFLOPS == nil || *p.ArchSpec.PeakGFLOPS != 82500 {
		t.Fatalf("expected initial PeakGFLOPS=82500, got %+v", p.ArchSpec)
	}

	// DA154: marking the metric refuted (or toolchain stale) must clear stale ArchSpec and stop overriding base.
	p2, err := st.RecordHardwareMetric(p.ID, nil, HardwareMetric{
		Key: "ceiling.peak_gflops", Value: 82500, Unit: "GFLOP/s", Scope: HardwareScopeToolchain,
		Status: HardwareStatusRefuted,
	})
	if err != nil {
		t.Fatal(err)
	}
	if p2.ArchSpec != nil && p2.ArchSpec.PeakGFLOPS != nil {
		t.Fatalf("expected refuted metric cleared from saved ArchSpec, got %v", *p2.ArchSpec.PeakGFLOPS)
	}
	mergedNil := p2.MergeArchSpec(nil)
	if mergedNil.PeakGFLOPS != nil {
		t.Fatalf("expected MergeArchSpec(nil) not to surface refuted PeakGFLOPS, got %v", *mergedNil.PeakGFLOPS)
	}
	mergedBase := p2.MergeArchSpec(&verify.ArchSpec{PeakGFLOPS: float64Ptr(50000)})
	if mergedBase.PeakGFLOPS == nil || *mergedBase.PeakGFLOPS != 50000 {
		t.Fatalf("expected base PeakGFLOPS=50000 preserved, got %v", mergedBase.PeakGFLOPS)
	}
	// Toolchain drift via markToolchainStale must also clear stale toolchain ArchSpec fields.
	staled := markToolchainStale(p)
	if staled.ArchSpec != nil && staled.ArchSpec.PeakGFLOPS != nil {
		t.Fatalf("expected markToolchainStale to clear PeakGFLOPS from ArchSpec, got %v", *staled.ArchSpec.PeakGFLOPS)
	}

	// DA155: corrupt JSON on disk must fail instead of overwriting the profile with a blank record.
	corruptPath := filepath.Join(st.hardwareDir(), p.ID+".json")
	if err := os.WriteFile(corruptPath, []byte("{corrupt-json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := st.RecordHardwareMetric(p.ID, nil, HardwareMetric{Key: "topology.num_cus", Value: 128}); err == nil {
		t.Fatalf("expected RecordHardwareMetric to fail on corrupt profile JSON")
	}
	if _, err := st.RecordHardwareFinding(p.ID, nil, HardwareFinding{Summary: "new finding"}); err == nil {
		t.Fatalf("expected RecordHardwareFinding to fail on corrupt profile JSON")
	}
	after, err := os.ReadFile(corruptPath)
	if err != nil || string(after) != "{corrupt-json" {
		t.Fatalf("expected corrupt profile file untouched on error, got %q (err=%v)", string(after), err)
	}
}
