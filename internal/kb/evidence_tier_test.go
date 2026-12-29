package kb

import (
	"bufio"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

type kbEvidenceRow struct {
	ID       string   `json:"id"`
	CardIDs  []string `json:"card_ids"`
	Machine  string   `json:"machine"`
	Arch     string   `json:"arch"`
	Operator string   `json:"operator"`
	Metric   string   `json:"metric"`
	Source   string   `json:"source"`
}

func loadKBEvidence(t *testing.T, path string) map[string][]kbEvidenceRow {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer f.Close()
	byCard := make(map[string][]kbEvidenceRow)
	seenID := make(map[string]bool)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var row kbEvidenceRow
		if err := json.Unmarshal([]byte(line), &row); err != nil {
			t.Fatalf("%s:%d invalid json: %v", path, lineNo, err)
		}
		if row.ID == "" || row.Machine == "" || row.Source == "" || len(row.CardIDs) == 0 {
			t.Fatalf("%s:%d incomplete evidence row: %+v", path, lineNo, row)
		}
		if seenID[row.ID] {
			t.Fatalf("%s:%d duplicate evidence id %q", path, lineNo, row.ID)
		}
		seenID[row.ID] = true
		for _, cid := range row.CardIDs {
			byCard[cid] = append(byCard[cid], row)
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan %s: %v", path, err)
	}
	return byCard
}

func validateCardEvidenceTier(card Card, evs []kbEvidenceRow) string {
	switch card.Status {
	case "measured":
		machines := make(map[string]bool)
		for _, e := range evs {
			machines[e.Machine] = true
		}
		if len(evs) < 2 && len(machines) < 2 {
			return "measured requires >=2 evidence rows or >=2 machines"
		}
	case "measured_single":
		if len(evs) < 1 {
			return "measured_single requires >=1 evidence row"
		}
	case "reference":
		// Allowed with 0 evidence rows.
	default:
		return "status must be measured, measured_single, or reference; got " + card.Status
	}
	return ""
}

func TestEvidenceTiersMatchLedger(t *testing.T) {
	st, err := Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	byCard := loadKBEvidence(t, store.KBEvidencePath("../../kb"))
	known := make(map[string]bool, len(st.Cards))
	counts := make(map[string]int)
	for _, c := range st.Cards {
		known[c.ID] = true
		counts[c.Status]++
		if msg := validateCardEvidenceTier(c, byCard[c.ID]); msg != "" {
			t.Errorf("card %s (%s): %s (evidence=%d)", c.ID, c.Path, msg, len(byCard[c.ID]))
		}
	}
	for cid := range byCard {
		if !known[cid] {
			t.Errorf("evidence ledger references unknown card id %q", cid)
		}
	}
	if counts["measured"] == 0 || counts["measured_single"] == 0 || counts["reference"] == 0 {
		t.Fatalf("expected all three tiers to be populated, got %+v", counts)
	}
	// Negative fixture: fake card claiming measured without evidence must fail.
	fake := Card{ID: "fake.missing-evidence", Status: "measured"}
	if msg := validateCardEvidenceTier(fake, nil); msg == "" {
		t.Fatalf("expected fake measured card with 0 evidence to fail validation")
	}
	fakeSingle := Card{ID: "fake.single-missing", Status: "measured_single"}
	if msg := validateCardEvidenceTier(fakeSingle, nil); msg == "" {
		t.Fatalf("expected fake measured_single card with 0 evidence to fail validation")
	}
}

func TestReferenceTierDemotedBy085(t *testing.T) {
	dir := t.TempDir()
	write := func(name, status string) {
		body := "---\nid: " + name + "\ntitle: " + name + "\nstatus: " + status + "\ncard_type: technique-card\narch: [gfx1100]\n---\nSplit kv shared latent cache optimization guide.\n"
		if err := os.WriteFile(filepath.Join(dir, name+".md"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("card_measured", "measured")
	write("card_reference", "reference")
	st, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	hits := st.SearchWithOptions("split kv shared latent cache", SearchOptions{Limit: 10, RequireArch: "gfx1100"})
	if len(hits) != 2 {
		t.Fatalf("got %d hits, want 2: %+v", len(hits), hits)
	}
	ratio := hits[1].Score / hits[0].Score
	if hits[0].ID != "card_measured" || hits[1].ID != "card_reference" || math.Abs(ratio-0.85) > 1e-6 {
		t.Fatalf("expected reference score = 0.85 * measured, got %+v (ratio=%.6f)", hits, ratio)
	}
}

func TestNineContradictionsResolved(t *testing.T) {
	st, err := Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	checks := []struct {
		id       string
		mustHave []string
	}{
		{"slow-llm-kernel-workflow", []string{"prohibited", "medium", "4.30x", "20.61x"}},
		{"karsi::maca.c600.tilelang-and-cpp-lowering", []string{"FlagTree", "2026-10", "50.2%", "4.87 ms"}},
		{"maca-porting-traps-and-dsl", []string{"13.7 TFLOPS", "16.1 TFLOPS", "122.42 TFLOPS", "50.2%"}},
		{"karsi::maca.c600.xcore1500.subsystem-cliffs", []string{"128 KiB", "131072", "xcore1000", "64 KiB"}},
		{"karsi::nvidia.sm89.triton.mrope-token-fused-and-eviction", []string{"48 MiB", "41 MiB", "18.5%", "-0.134%"}},
		{"karsi::nvidia.sm89.triton.deepseek-rmsnorm-slice-and-l2-gate", []string{"48 MiB", "7x1024", "gfx1100"}},
		{"flash-mla-split-kv-lse", []string{"seq_kv > 1024", "2.14x", "0.57x", "0.89x"}},
		{"karsi::nvidia.sm80.ptx.dual32-argmax-vs-int64-pack", []string{"sm_80", "ISA-inferred", "1.0531x", "gfx1100"}},
		{"triton-rocm-rdna3-tuning", []string{"96 MiB Infinity Cache", "6 MiB L2", "32 MiB", "1,571 GB/s", "832 GB/s"}},
		{"rdna3-rows-experiments", []string{"sm_89", "7x1024", "gfx1100"}},
	}
	for _, tc := range checks {
		c, ok := st.Get(tc.id)
		if !ok {
			t.Fatalf("missing card %s", tc.id)
		}
		hay := c.Content + "\n" + c.Boundary + "\n" + c.CostVeto + "\n" + c.Summary
		for _, tok := range tc.mustHave {
			if !strings.Contains(hay, tok) {
				t.Errorf("card %s missing expected contradiction resolution token %q", tc.id, tok)
			}
		}
	}
}

func TestNewMeasuredExperiencesRecallAndHoldout(t *testing.T) {
	st, err := Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		id     string
		arch   string
		task   string
		query  string
		status string
	}{
		{
			id:     "karsi::amd.gfx1100.triton.dynamic-ktile-vs-static-range-spill",
			arch:   "gfx1100",
			task:   "chunk_delta_rule_output",
			query:  "gfx1100 dynamic range num_warps 1024 2048 CTAs static_range spill",
			status: "measured",
		},
		{
			id:     "rdna3-attention-experiments",
			arch:   "gfx1100",
			task:   "mla_paged_decode",
			query:  "mla_paged_decode DCK=128 sequential Q/K chunking",
			status: "measured",
		},
		{
			id:     "zoo-sparse-attention-dsa",
			arch:   "gfx1100",
			task:   "dsa_sparse_attention",
			query:  "dsa sparse attention _compact_kernel tl.cumsum cnt_ptr",
			status: "measured",
		},
		{
			id:     "rdna3-native-hip-wmma-and-compile",
			arch:   "gfx1100",
			task:   "muse_swa_qknorm_gated_decode",
			query:  "PYTORCH_ROCM_ARCH gfx1100 load_inline __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32",
			status: "measured",
		},
	}
	for _, tc := range cases {
		c, ok := st.Get(tc.id)
		if !ok {
			t.Fatalf("missing card %s", tc.id)
		}
		if c.Status != tc.status {
			t.Errorf("%s status=%q, want %q", tc.id, c.Status, tc.status)
		}
		top := st.SearchWithOptions(tc.query, SearchOptions{Limit: 5, RequireArch: tc.arch})
		if !slices.ContainsFunc(top, func(h SearchHit) bool { return h.ID == tc.id && h.Status == tc.status }) {
			t.Errorf("%s not found in top 5 for query %q: %+v", tc.id, tc.query, top)
		}
		if !slices.Contains(st.SameTaskCards(tc.task), tc.id) {
			t.Errorf("%s missing from SameTaskCards(%q)", tc.id, tc.task)
		}
		held := st.SearchWithOptions(tc.query, SearchOptions{Limit: len(st.Cards), RequireArch: tc.arch, HoldoutTask: tc.task})
		if slices.ContainsFunc(held, func(h SearchHit) bool { return h.ID == tc.id }) {
			t.Errorf("%s leaked under HoldoutTask=%q", tc.id, tc.task)
		}
	}
}

func TestHardwareProfilesAligned(t *testing.T) {
	read := func(p string) map[string]any {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var m map[string]any
		if err := json.Unmarshal(b, &m); err != nil {
			t.Fatal(err)
		}
		return m
	}
	r := read("../../hardware/profiles/rx7900xtx-gfx1100.json")
	ras := r["arch_spec"].(map[string]any)
	if int64(ras["l2_cache_bytes"].(float64)) != 100663296 {
		t.Fatalf("rx7900xtx l2_cache_bytes=%v, want 100663296 (96 MiB)", ras["l2_cache_bytes"])
	}
	rm := r["metrics"].(map[string]any)
	if int64(rm["topology.dedicated_l2_bytes"].(map[string]any)["value"].(float64)) != 6291456 {
		t.Fatalf("rx7900xtx dedicated_l2_bytes mismatch")
	}
	if int64(rm["topology.hip_wgp_multiprocessor_count"].(map[string]any)["value"].(float64)) != 48 {
		t.Fatalf("rx7900xtx hip_wgp_multiprocessor_count mismatch")
	}
	c := read("../../hardware/profiles/c600-xcore1500.json")
	cas := c["arch_spec"].(map[string]any)
	if int64(cas["max_shared_mem_per_cu_bytes"].(float64)) != 131072 {
		t.Fatalf("c600 max_shared_mem_per_cu_bytes=%v, want 131072 (128 KiB)", cas["max_shared_mem_per_cu_bytes"])
	}
	if int64(cas["l2_cache_bytes"].(float64)) != 2097152 || int64(cas["num_cus"].(float64)) != 32 {
		t.Fatalf("c600 l2/cus mismatch: %+v", cas)
	}
}
