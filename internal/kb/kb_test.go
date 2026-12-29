package kb

import (
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
	"os"
	"path/filepath"
	"testing"
)

func TestKBLoadSearchAndList(t *testing.T) {
	dir := t.TempDir()
	_ = os.WriteFile(filepath.Join(dir, "vec4.md"), []byte("---\nid: vec4\ntitle: Vectorized Load\nbackend: cuda\ntags: [memory, coalescing, vec4]\n---\nUse 128-bit float4 coalesced loads to saturate HBM bandwidth.\n"), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "swizzle.json"), []byte(`{"id":"swizzle","title":"Shared Memory Swizzle","tags":["smem","bank-conflict"],"backend":"generic","content":"XOR swizzle shared memory indices to eliminate 32-way bank conflicts."}`), 0o644)

	st, err := Load(dir)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	if len(st.List()) != 2 {
		t.Fatalf("expected 2 cards, got %d", len(st.List()))
	}
	hits := st.Search("float4 coalesced bandwidth", 3)
	if len(hits) == 0 || hits[0].ID != "vec4" {
		t.Fatalf("expected vec4 first hit, got %+v", hits)
	}
	hits2 := st.Search("bank conflicts swizzle", 3)
	if len(hits2) == 0 || hits2[0].ID != "swizzle" {
		t.Fatalf("expected swizzle first hit, got %+v", hits2)
	}
}

func TestRepoKBCardsLoadAndSearch(t *testing.T) {
	kbDir := filepath.Join("..", "..", "kb")
	st, err := Load(kbDir)
	if err != nil {
		t.Fatalf("Load(%s) failed: %v", kbDir, err)
	}
	cases := []struct {
		query  string
		wantID string
	}{
		{"xcore1500 bsmcnt MACA_SMALL_PAGESIZE_ENABLE", "maca-toolchain-and-arch-tuning"},
		{"csa hca ragged metadata graph capture", "zoo-compressed-sparse-attention-v4"},
		{"fnuz exponent bias dp-attention", "flash-mla-split-kv-lse"},
		{"mtreg streg shared_memeory_occupancy STALL_001", "maca-xcore-occupancy-and-stalls"},
		{"TRAP_06 mcMalloc interleave4 block_m=8", "maca-porting-traps-and-dsl"},
		{"half128_skip k_scale butterfly-shuffle H_idx", "zoo-sparse-attention-dsa"},
		{"656B empty-split lse=-inf swizzle", "flash-mla-split-kv-lse"},
		{"ETAP symmetric 16x16 MACA disable", "flash-mla-etap-and-anti-cheat"},
		{"TRAP_09 swizzle_bytes KP26 FlagTree", "maca-porting-traps-and-dsl"},
		{"gated_delta_rule_update mrope topk_filter moe_align_block_size", "zoo-linear-attention-and-routing"},
		{"return_indices max.s64 shfl.sync pre-exp", "karsi::nvidia.sm80.ptx.dual32-argmax-vs-int64-pack"},
		{"mid_out torch.empty empty split NaN lse", "karsi::generic.triton.splitkv-empty-split-lse-mask"},
		{"float8_e4m3fnuz block_scaled_mm uint8 bitshift 12582912", "karsi::nvidia.sm80.triton.fp8-u8-rne-and-blockscaled-tc"},
		{"Resident-A Tail-Split Paired-M64 Soft-FP8 MoE", "karsi::maca.xcore.softfp8.moe-resident-a-and-tailsplit"},
		{"STOP_REORDERING arrive_gvmcnt launch_bounds LoadBuffer KP29 KP30 KP31", "karsi::maca.xcore.mxcc.doublebuf-spill-and-gvmcnt-trap"},
		{"libmcpti domain_g l2_subp1_total_write_sector_queries tensor_pipe_active_cycles oproj", "karsi::maca.c600.mcpti.onchip-l2-wsm-diagnosis"},
		{"ExtensionFileLoader cpp_extension setup.py x.copy_ allocator C600", "karsi::maca.c600.runtime.extension-build-and-graph-calibration"},
		{"TRAP_10 TRAP_11 TRAP_12 KP29 KP30 KP31", "maca-porting-traps-and-dsl"},
		{"MEMBAR.ALL.GPU shared::cluster st.async cp.async.bulk FENCE.VIEW.ASYNC.S", "karsi::nvidia.sm90-sm100.ptx.cluster-sync-and-war-trap"},
	}
	for _, tc := range cases {
		hits := st.Search(tc.query, 3)
		if len(hits) == 0 {
			t.Fatalf("query %q returned no hits", tc.query)
		}
		found := false
		for _, h := range hits {
			if h.ID == tc.wantID {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("query %q expected %q in top 3 hits, got %+v", tc.query, tc.wantID, hits)
		}
	}

	// Strict arch isolation: SM90/SM100 cluster DSM card must recall on sm_90/sm_100 and stay blocked on sm_80/gfx1100/xcore1500.
	for _, okArch := range []string{"sm_90", "sm_100"} {
		hits := st.SearchWithOptions("shared::cluster FENCE.VIEW.ASYNC.S st.async", SearchOptions{
			Limit:       3,
			RequireArch: okArch,
		})
		if len(hits) == 0 || hits[0].ID != "karsi::nvidia.sm90-sm100.ptx.cluster-sync-and-war-trap" {
			t.Fatalf("RequireArch=%q expected sm90-sm100 cluster sync card first, got %+v", okArch, hits)
		}
	}
	for _, blockedArch := range []string{"sm_80", "gfx1100", "xcore1500"} {
		hits := st.SearchWithOptions("shared::cluster FENCE.VIEW.ASYNC.S st.async", SearchOptions{
			Limit:       5,
			RequireArch: blockedArch,
		})
		for _, h := range hits {
			if h.ID == "karsi::nvidia.sm90-sm100.ptx.cluster-sync-and-war-trap" {
				t.Fatalf("RequireArch=%q must block SM90/SM100 cluster card, got %+v", blockedArch, h)
			}
		}
	}

	// Strict arch isolation for new C600 MCPTI & extension calibration cards: recall on xcore1500, block on sm_80/gfx1100.
	c600Hits := st.SearchWithOptions("libmcpti domain_g ExtensionFileLoader cpp_extension x.copy_", SearchOptions{
		Limit:       5,
		RequireArch: "xcore1500",
	})
	for _, wantID := range []string{
		"karsi::maca.c600.mcpti.onchip-l2-wsm-diagnosis",
		"karsi::maca.c600.runtime.extension-build-and-graph-calibration",
	} {
		found := false
		for _, h := range c600Hits {
			if h.ID == wantID {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("RequireArch=xcore1500 expected %q, got %+v", wantID, c600Hits)
		}
	}
	for _, foreign := range []string{"sm_80", "gfx1100"} {
		fhits := st.SearchWithOptions("libmcpti domain_g ExtensionFileLoader cpp_extension x.copy_", SearchOptions{
			Limit:       5,
			RequireArch: foreign,
		})
		for _, h := range fhits {
			if h.ID == "karsi::maca.c600.mcpti.onchip-l2-wsm-diagnosis" ||
				h.ID == "karsi::maca.c600.runtime.extension-build-and-graph-calibration" {
				t.Fatalf("RequireArch=%q leaked C600 card %q", foreign, h.ID)
			}
		}
	}

	// Bidirectional xcore* <-> maca recall across new C600 DeepSeek Flash cards + wave64 isolation.
	for _, macaArch := range []string{"xcore1000", "xcore1500", "xcore1600", "c600", "c600-a", "metax-maca-xcore1500", "maca"} {
		if got := verify.WaveModeTag(macaArch); got != "wave64" {
			t.Fatalf("verify.WaveModeTag(%q) = %q, want wave64", macaArch, got)
		}
		hits := st.SearchWithOptions("mla 656B dsa 64lane softfp8 triple bf16 singlewave gdn mtp", SearchOptions{
			Limit:         12,
			RequireArch:   macaArch,
			ActiveSignals: []string{"mla_latent_kv", "precision_fail", "high_cancellation"},
		})
		gotIDs := make(map[string]bool, len(hits))
		for _, h := range hits {
			gotIDs[h.ID] = true
			for _, a := range h.Arch {
				if a == "sm_90" || a == "sm_80" || a == "gfx1100" {
					t.Fatalf("RequireArch=%q leaked non-MACA card %q (%v)", macaArch, h.ID, h.Arch)
				}
			}
		}
		for _, want := range []string{
			"karsi::maca.c600.mla.656b-wave64-paged",
			"karsi::maca.c600.dsa.64lane-sparse-attention",
			"karsi::maca.c600.softfp8.triple-bf16-and-gemm",
			"karsi::maca.c600.norm-gdn-mtp.singlewave-recurrence",
		} {
			if !gotIDs[want] {
				t.Fatalf("RequireArch=%q missing C600 card %q in %+v", macaArch, want, gotIDs)
			}
		}
	}

	// Native C++ escalation card and Wave64 CostVeto guardrails on generic Triton cards.
	escHits := st.Search("moe_sum_reduce glm53_prefill_dense muse load_inline", 5)
	foundEsc := false
	for _, h := range escHits {
		if h.ID == "karsi::generic.native-cpp.triton-ceiling-escalation" {
			foundEsc = true
		}
	}
	if !foundEsc {
		t.Fatalf("expected native-cpp escalation card in top 5 hits, got %+v", escHits)
	}
	for _, gid := range []string{
		"karsi::generic.triton.flash-attention-split-kv",
		"karsi::generic.triton.mla-16head-mqa-shared-ckv-prefill",
		"karsi::generic.triton.deltanet-chunked-vsliced-recurrence",
		"karsi::generic.triton.high-leverage-structural-laws",
	} {
		card, ok := st.Get(gid)
		if !ok || card.CostVeto == "" {
			t.Fatalf("expected non-empty CostVeto on generic card %q (ok=%v veto=%q)", gid, ok, card.CostVeto)
		}
	}
}

func TestDiscoverDir(t *testing.T) {
	tmp := t.TempDir()
	if r, err := filepath.EvalSymlinks(tmp); err == nil {
		tmp = r
	}
	mkdir := func(rel string) string {
		p := filepath.Join(tmp, rel)
		if err := os.MkdirAll(p, 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}
	mkfile := func(rel string) string {
		p := filepath.Join(tmp, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("bin"), 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}

	emptyCwd := mkdir("empty")
	cwdWithKB := mkdir("repo")
	cwdKB := mkdir("repo/kb")
	envKB := mkdir("env-kb")
	customExplicit := filepath.Join(tmp, "does-not-exist-custom")

	// 1. Explicit non-"kb" path is returned verbatim even if missing.
	if got := discoverDirFrom(customExplicit, envKB, cwdWithKB, ""); got != customExplicit {
		t.Fatalf("explicit custom: got %q, want %q", got, customExplicit)
	}
	// 2. Explicit "kb" prefers existing ./kb in cwd.
	if got := discoverDirFrom("kb", envKB, cwdWithKB, ""); got != "kb" {
		t.Fatalf("explicit kb with cwd/kb: got %q, want %q", got, "kb")
	}
	// 3. KARSI_KB_DIR beats cwd/kb when explicit is empty.
	if got := discoverDirFrom("", envKB, cwdWithKB, ""); got != envKB {
		t.Fatalf("env dir: got %q, want %q", got, envKB)
	}
	// 4. cwd/kb is used when explicit and env are empty.
	if got := discoverDirFrom("", "", cwdWithKB, ""); got != cwdKB {
		t.Fatalf("cwd/kb: got %q, want %q", got, cwdKB)
	}
	// 5. <exeDir>/kb.
	exeSame := mkfile("same/kernel-agent-rsi")
	sameKB := mkdir("same/kb")
	if got := discoverDirFrom("", "", emptyCwd, exeSame); got != sameKB {
		t.Fatalf("exeDir/kb: got %q, want %q", got, sameKB)
	}
	// 6. <exeDir>/../kb including invocation via symlink.
	exeParent := mkfile("bundle/bin/kernel-agent-rsi")
	parentKB := mkdir("bundle/kb")
	symDir := mkdir("localbin")
	symPath := filepath.Join(symDir, "kernel-agent-rsi")
	if err := os.Symlink(exeParent, symPath); err != nil {
		t.Fatal(err)
	}
	if got := discoverDirFrom("", "", emptyCwd, symPath); got != parentKB {
		t.Fatalf("symlink exeDir/../kb: got %q, want %q", got, parentKB)
	}
	// 7. <exeDir>/../share/kernel-agent-rsi/kb.
	exeShare := mkfile("prefix/bin/kernel-agent-rsi")
	shareKB := mkdir("prefix/share/kernel-agent-rsi/kb")
	if got := discoverDirFrom("", "", emptyCwd, exeShare); got != shareKB {
		t.Fatalf("exeDir/../share/kernel-agent-rsi/kb: got %q, want %q", got, shareKB)
	}
	// 8. Fallback to "kb" when nothing exists.
	exeAlone := mkfile("alone/kernel-agent-rsi")
	if got := discoverDirFrom("", "", emptyCwd, exeAlone); got != "kb" {
		t.Fatalf("fallback: got %q, want %q", got, "kb")
	}
}

func TestLoadSkipsSymlinks(t *testing.T) {
	dir := t.TempDir()
	outside := t.TempDir()
	ext := filepath.Join(outside, "ext.md")
	if err := os.WriteFile(ext, []byte("---\nid: ext\ntitle: External\n---\nExternal card.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "local.md"), []byte("---\nid: local\ntitle: Local\n---\nLocal card.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(ext, filepath.Join(dir, "link.md")); err != nil {
		t.Fatal(err)
	}
	st, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	cards := st.List()
	sawLocal := false
	for _, c := range cards {
		if c.ID == "ext" {
			t.Fatalf("expected symlink card to be skipped, found %+v", c)
		}
		if c.ID == "local" {
			sawLocal = true
		}
	}
	if !sawLocal || len(cards) != 1 {
		t.Fatalf("expected exactly 1 local card loaded, got %+v", cards)
	}
}

func TestSearchWithOptionsFiltersExcludedBackendAndExtractsRelevantLines(t *testing.T) {
	kbDir := filepath.Join("..", "..", "kb")
	st, err := Load(kbDir)
	if err != nil {
		t.Fatalf("Load(%s) failed: %v", kbDir, err)
	}
	checks := []struct {
		query string
		want  string
	}{
		{"causal_conv1d initial_state depthwise triton", "initial_state"},
		{"moe_topk_gating_softmax expert_groups topk triton", "expert_groups"},
		{"mla_decode_attention kv_lora_rank split-kv triton", "BLOCK_H=16"},
		{"mla_paged_decode avg_blocks ragged seqlens split-kv starvation", "avg_blocks"},
	}
	for _, tc := range checks {
		hits := st.SearchWithOptions(tc.query, SearchOptions{
			Limit:           4,
			MaxSnippetRunes: 1600,
			ExcludeBackends: []string{"maca"},
			PreferBackends:  []string{"triton", "rocm", "generic"},
		})
		if len(hits) == 0 {
			t.Fatalf("query %q returned no hits", tc.query)
		}
		foundWant := false
		for _, h := range hits {
			if h.Backend == "maca" {
				t.Fatalf("query %q returned excluded maca card %q", tc.query, h.ID)
			}
			if len(h.Snippet) > 0 && containsFold(h.Snippet, tc.want) {
				foundWant = true
			}
		}
		if !foundWant {
			t.Fatalf("query %q expected %q in returned snippets, got %+v", tc.query, tc.want, hits)
		}
	}
}

func containsFold(s, sub string) bool {
	return len(sub) == 0 || len(s) >= len(sub) && func() bool {
		for i := 0; i+len(sub) <= len(s); i++ {
			match := true
			for j := 0; j < len(sub); j++ {
				a, b := s[i+j], sub[j]
				if a >= 'A' && a <= 'Z' {
					a += 'a' - 'A'
				}
				if b >= 'A' && b <= 'Z' {
					b += 'a' - 'A'
				}
				if a != b {
					match = false
					break
				}
			}
			if match {
				return true
			}
		}
		return false
	}()
}

func TestStrictArchWaveIsolationGetAndIndex(t *testing.T) {
	dir := t.TempDir()
	// Skip index.json manifest.
	_ = os.WriteFile(filepath.Join(dir, "index.json"), []byte(`{"schema":"clean-1.3","count":2}`), 0o644)
	// gfx1100 clean-1.3 JSON card.
	gfx1100Card := `{
		"store": "gpu_wiki",
		"wiki_id": "amd.gfx1100.wmma.test",
		"source": "kernel_wiki",
		"schema_version": "clean-1.3",
		"type": "anti-strategy",
		"status": "validated",
		"applies_to": {"vendor": "amd", "arch": ["gfx1100"], "wave_mode": "wave32", "dsl": ["triton"], "operators": ["gemm"]},
		"when_conditions": {"when_narrow": "WMMA tile > 16", "when_broad": "Wave32 dual VGPR"},
		"ace_counters": {"helpful": 5, "harmful": 0},
		"index_summary": "Avoid oversized WMMA accumulator grid on gfx1100.",
		"payload": {"failure_category": "hardware_limit", "mechanism": "1536 VGPR per SIMD with 24-VGPR granule drops occupancy sharply."}
	}`
	_ = os.WriteFile(filepath.Join(dir, "gfx1100.json"), []byte(gfx1100Card), 0o644)
	// gfx942 wave64 card (must NOT leak into gfx1100 queries).
	_ = os.WriteFile(filepath.Join(dir, "gfx942.md"), []byte("---\nid: amd-cdna3-mfma\nbackend: rocm\narch: [gfx942]\nwave_mode: wave64\ncard_type: technique-card\ntags: [wmma, gemm, vgpr]\n---\nUse v_mfma_f32_32x32x8_f16 with AccVGPR pool.\n"), 0o644)
	// generic Triton card (allowed on gfx1100).
	_ = os.WriteFile(filepath.Join(dir, "generic.md"), []byte("---\nid: generic-triton-gemm\nbackend: triton\ncard_type: technique-card\ntags: [gemm, tiling]\n---\nGeneric tiled GEMM pattern.\n"), 0o644)

	st, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if len(st.Cards) != 3 {
		t.Fatalf("expected 3 cards (index.json skipped), got %d", len(st.Cards))
	}

	hits := st.SearchWithOptions("gemm vgpr wmma", SearchOptions{
		Limit:           10,
		RequireArch:     "gfx1100",
		RequireWaveMode: "wave32",
		ExcludeBackends: []string{"maca", "cuda"},
	})
	for _, h := range hits {
		if h.ID == "amd-cdna3-mfma" {
			t.Fatalf("cross-arch leak: gfx942 wave64 card returned for gfx1100 wave32: %+v", h)
		}
	}
	if len(hits) == 0 || hits[0].ID != "amd.gfx1100.wmma.test" {
		t.Fatalf("expected exact gfx1100 card ranked first, got %+v", hits)
	}

	// Untruncated Get by ID.
	card, ok := st.Get("amd.gfx1100.wmma.test")
	if !ok {
		t.Fatalf("expected Get to find amd.gfx1100.wmma.test")
	}
	if card.WaveMode != "wave32" || card.FailureCategory != "hardware_limit" || card.Helpful != 5 {
		t.Fatalf("unexpected structured card fields: %+v", card)
	}
	if card.Content == "" {
		t.Fatalf("expected non-empty rendered content")
	}

	// Single-line index catalog.
	catalog := FormatIndexCatalog(hits, 400)
	if catalog == "" || len(catalog) > 400 {
		t.Fatalf("unexpected catalog len=%d: %q", len(catalog), catalog)
	}
	for _, want := range []string{"amd.gfx1100.wmma.test", "anti-strategy", "gfx1100", "+5/-0", "WHEN:"} {
		found := false
		for i := 0; i+len(want) <= len(catalog); i++ {
			if catalog[i:i+len(want)] == want {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("catalog missing %q: %q", want, catalog)
		}
	}
}

func TestExcludeBackendsKeepsCardsThatOnlyMentionTheBackend(t *testing.T) {
	st, err := Load(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatal(err)
	}
	has := func(hits []SearchHit, id string) bool {
		for _, h := range hits {
			if h.ID == id {
				return true
			}
		}
		return false
	}
	// MACA scope excludes rocm and cuda, but these cards only carry them as tags.
	hits := st.SearchWithOptions("warp64 wavefront mask barrier shuffle ptx", SearchOptions{
		Limit: 40, ExcludeBackends: []string{"cuda", "rocm", "rdna3"}, RequireArch: "maca", RequireWaveMode: "wave64",
	})
	for _, id := range []string{"wavefront64-portability", "karsi::maca.c600.wave64.mask-and-ptx-trap"} {
		if !has(hits, id) {
			t.Errorf("MACA scope dropped %s", id)
		}
	}
	hits = st.SearchWithOptions("lds residency output reuse sparse attention", SearchOptions{
		Limit: 40, ExcludeBackends: []string{"cuda", "cdna"}, RequireArch: "gfx1100",
	})
	if !has(hits, "lds-residency-and-output-reuse") {
		t.Error("RDNA3 scope dropped a generic card")
	}
}

func TestArchFamilyMatchingRecallsGfx1100WithoutCrossVendorBleed(t *testing.T) {
	st, err := Load(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatal(err)
	}
	hasGfx1100Card := func(hits []SearchHit) bool {
		for _, h := range hits {
			for _, a := range h.Arch {
				if a == "gfx1100" {
					return true
				}
			}
		}
		return false
	}
	for _, archAlias := range []string{"rocm", "rdna3", "gfx1100"} {
		hits := st.SearchWithOptions("wave32 mla paged decode splitk vector load", SearchOptions{
			Limit:       30,
			RequireArch: archAlias,
		})
		if !hasGfx1100Card(hits) {
			t.Fatalf("RequireArch=%q failed to recall gfx1100 JSON cards (got %d hits)", archAlias, len(hits))
		}
	}
	// Cross-vendor or sibling AMD CDNA3 arch must NOT match RDNA3 gfx1100-only cards.
	for _, foreignArch := range []string{"sm_89", "gfx942"} {
		hits := st.SearchWithOptions("wave32 mla paged decode splitk vector load", SearchOptions{
			Limit:       30,
			RequireArch: foreignArch,
		})
		if hasGfx1100Card(hits) {
			t.Fatalf("RequireArch=%q leaked a gfx1100-only card into foreign arch hits", foreignArch)
		}
	}

	// Verify sm_80 recalls NVIDIA PTX dual32 argmax card without leaking into gfx1100 or maca.
	sm80Hits := st.SearchWithOptions("moe_topk_gating_softmax return_indices ptx int64", SearchOptions{
		Limit:       20,
		RequireArch: "sm_80",
	})
	foundSM80 := false
	for _, h := range sm80Hits {
		if h.ID == "karsi::nvidia.sm80.ptx.dual32-argmax-vs-int64-pack" {
			foundSM80 = true
		}
	}
	if !foundSM80 {
		t.Fatalf("RequireArch=sm_80 failed to recall sm80 PTX dual32 card: %+v", sm80Hits)
	}
	for _, nonNvidia := range []string{"gfx1100", "maca"} {
		nhits := st.SearchWithOptions("moe_topk_gating_softmax return_indices ptx int64", SearchOptions{
			Limit:       20,
			RequireArch: nonNvidia,
		})
		for _, h := range nhits {
			if h.ID == "karsi::nvidia.sm80.ptx.dual32-argmax-vs-int64-pack" {
				t.Fatalf("RequireArch=%q leaked sm_80 card into non-NVIDIA hits", nonNvidia)
			}
		}
	}
}

func TestGlobalVetoBlocksNegativeTransferAndDeOverfitsGeneralCards(t *testing.T) {
	st, err := Load(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatal(err)
	}

	// 1. Exact Muse OOD query in draft stage MUST NOT recall MLA-512 or Dual-BF16 residual cards,
	//    and MUST recall dynamic per-seqlen Split-KV / high-leverage structural laws.
	museQuery := "triton flash decoding split kv gqa attention sliding window"
	draftHits := st.SearchWithOptions(museQuery, SearchOptions{
		Limit:           5,
		RequireArch:     "rx7900xtx-gfx1100",
		ExcludeBackends: []string{"maca", "cuda"},
		PreferBackends:  []string{"triton", "rocm", "generic"},
		Stage:           "draft",
	})
	if len(draftHits) == 0 {
		t.Fatalf("expected hits for %q", museQuery)
	}
	foundSplitKV := false
	for _, h := range draftHits {
		if h.ID == "zoo-flash-mla-decode-prefill" || h.ID == "karsi::generic.triton.dual-bf16-residual-mma" {
			t.Fatalf("negative-transfer leak: high-cost MLA/Dual-BF16 card %q was recalled on general GQA/SWA draft query", h.ID)
		}
		if h.ID == "karsi::generic.triton.flash-attention-split-kv" || h.ID == "karsi::generic.triton.high-leverage-structural-laws" {
			foundSplitKV = true
		}
	}
	if !foundSplitKV {
		t.Fatalf("expected dynamic Split-KV or high-leverage structural law in top 5 hits, got %+v", draftHits)
	}

	// 1b. Composite hardware profile IDs ("rx7900xtx-gfx1100", "nvidia-a100-sm80", "mi300x-gfx942")
	//     must infer wave width AND retain exact chip cards (e.g. gfx1100 WMMA / RDNA3 tuning).
	if got := verify.WaveModeTag("rx7900xtx-gfx1100"); got != "wave32" {
		t.Fatalf("verify.WaveModeTag(rx7900xtx-gfx1100) = %q, want wave32", got)
	}
	if got := verify.WaveModeTag("mi300x-gfx942"); got != "wave64" {
		t.Fatalf("verify.WaveModeTag(mi300x-gfx942) = %q, want wave64", got)
	}
	gfxHits := st.SearchWithOptions("WMMA VGPR matrix_instr_nonkdim wave32", SearchOptions{
		Limit:       5,
		RequireArch: "rx7900xtx-gfx1100",
	})
	foundGfx1100 := false
	for _, h := range gfxHits {
		if h.ID == "karsi::amd.gfx1100.wmma.vgpr-cliff" || h.ID == "triton-rocm-rdna3-tuning" {
			foundGfx1100 = true
		}
	}
	if !foundGfx1100 {
		t.Fatalf("composite RequireArch=rx7900xtx-gfx1100 dropped gfx1100 cards: %+v", gfxHits)
	}

	// 2. Unlocking precision_fail signal in refine stage MUST admit Dual-BF16 with explicit COST_VETO warning.
	precHits := st.SearchWithOptions("bf16 tensor core dot cancellation", SearchOptions{
		Limit:         5,
		RequireArch:   "rx7900xtx-gfx1100",
		Stage:         "refine",
		ActiveSignals: []string{"precision_fail"},
	})
	foundDual := false
	for _, h := range precHits {
		if h.ID == "karsi::generic.triton.dual-bf16-residual-mma" {
			foundDual = true
			if !containsFold(h.Snippet, "COST_VETO:") {
				t.Fatalf("expected COST_VETO banner in Dual-BF16 snippet, got %q", h.Snippet)
			}
		}
	}
	if !foundDual {
		t.Fatalf("expected Dual-BF16 card unlocked when ActiveSignals=[precision_fail], got %+v", precHits)
	}

	// 3. General RDNA3 / fused-ops cards and SKILL.md must not hardcode Atrex benchmark operator names.
	bannedLabels := []string{"fused_qkv_rope", "moe_topk_gating_softmax", "silu_and_mul"}
	for _, rel := range []string{
		filepath.Join("..", "..", "kb", "triton-rocm-rdna3-tuning.md"),
		filepath.Join("..", "..", "kb", "zoo-triton-fused-ops.md"),
		filepath.Join("..", "..", "skills", "kernel-agent-rsi", "SKILL.md"),
	} {
		raw, err := os.ReadFile(rel)
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		txt := string(raw)
		for _, bad := range bannedLabels {
			if containsFold(txt, bad) {
				t.Fatalf("de-overfit guard failed: %s still hardcodes benchmark operator name %q", rel, bad)
			}
		}
	}
}

func TestEvoKernelQ1Q2StageAndHarmfulDecay(t *testing.T) {
	dir := t.TempDir()
	_ = os.WriteFile(filepath.Join(dir, "q1.md"), []byte("---\nid: q1-base\nbackend: triton\nstage: q1_draft\n---\nFuse tiled load and reduction in float32.\n"), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "q2.md"), []byte("---\nid: q2-spill\nbackend: triton\nstage: q2_refine\nbottleneck_tags: [REGISTER_OR_SRAM_SPILL]\n---\nFuse tiled load and reduction in float32.\n"), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "harmful.md"), []byte("---\nid: q1-harmful\nbackend: triton\nstage: q1_draft\nhelpful: 0\nharmful: 4\n---\nFuse tiled load and reduction in float32.\n"), 0o644)

	st, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	draft := st.SearchWithOptions("fuse tiled load reduction float32", SearchOptions{Stage: "draft", Limit: 3})
	if len(draft) != 3 || draft[0].ID != "q1-base" || draft[2].ID != "q1-harmful" {
		t.Fatalf("unexpected draft ranking: %+v", draft)
	}
	refine := st.SearchWithOptions("fuse tiled load reduction float32", SearchOptions{
		Stage:         "refine",
		DominantBound: "REGISTER_OR_SRAM_SPILL",
		Limit:         3,
	})
	if len(refine) != 3 || refine[0].ID != "q2-spill" {
		t.Fatalf("expected bottleneck-matched q2-spill ranked first in refine stage, got %+v", refine)
	}
}

func TestWikiScoreConfidenceFadeTypePriorAndDriftDemotion(t *testing.T) {
	dir := t.TempDir()
	body := "Tiled warp reduction using shared memory buffer.\n"
	// Use equal-token-length IDs so BM25 document-length normalization is identical across cards.
	_ = os.WriteFile(filepath.Join(dir, "n0.md"), []byte("---\nid: card-n0\nbackend: triton\n---\n"+body), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "n1.md"), []byte("---\nid: card-n1\nbackend: triton\nhelpful: 1\nharmful: 0\n---\n"+body), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "n8.md"), []byte("---\nid: card-n8\nbackend: triton\nhelpful: 50\nharmful: 0\n---\n"+body), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "tc.md"), []byte("---\nid: card-tc\nbackend: triton\ncard_type: technique-card\n---\n"+body), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "as.md"), []byte("---\nid: card-as\nbackend: triton\ncard_type: anti-strategy\nbottleneck_tags: [REGISTER_OR_SRAM_SPILL]\n---\n"+body), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "dc.md"), []byte("---\nid: card-dc\nbackend: triton\ncard_type: doc\n---\n"+body), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "st.md"), []byte("---\nid: card-st\nbackend: triton\ncard_type: technique-card\nstatus: reference_only_needs_revalidation\n---\n"+body), 0o644)

	st, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	hits := st.SearchWithOptions("tiled warp reduction shared memory buffer", SearchOptions{
		DominantBound: "REGISTER_OR_SRAM_SPILL",
		Limit:         10,
	})
	byID := make(map[string]float64, len(hits))
	for _, h := range hits {
		byID[h.ID] = h.Score
	}
	neutral := byID["card-n0"]
	if neutral <= 0 {
		t.Fatalf("expected positive baseline score, got %+v", byID)
	}
	// 1. Confidence fade-in: 1 win should lift less than proven card, and proven card is capped at <= 1.35x.
	if !(byID["card-n1"] > neutral && byID["card-n8"] > byID["card-n1"]) {
		t.Fatalf("expected monotonic confidence fade-in card-n0 < card-n1 < card-n8, got %+v", byID)
	}
	if ratio := byID["card-n8"] / neutral; ratio > 1.351 {
		t.Fatalf("expected bounded positive feedback cap <=1.35x, got %.4fx", ratio)
	}
	// 2. Type prior & active warning lift: anti-strategy matching dominant bound > technique-card > doc.
	if !(byID["card-as"] > byID["card-tc"] && byID["card-tc"] > byID["card-dc"]) {
		t.Fatalf("expected card-as > card-tc > card-dc under matched bottleneck, got %+v", byID)
	}
	// 3. Drifted status demotion: stale technique-card == 0.80x active technique-card.
	if got := byID["card-st"] / byID["card-tc"]; got < 0.799 || got > 0.801 {
		t.Fatalf("expected drifted status demotion ratio 0.80, got %.4f", got)
	}
}
