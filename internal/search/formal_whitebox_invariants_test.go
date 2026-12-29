package search

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func formalBottleneckSpec(
	nSpills, nRegs int,
	occCliff, profile string,
	gpuEventUs, physRoofPct float64,
	launchBound bool,
	bucketSpeeds, bucketPhys []float64,
) (string, float64) {
	roofPct := round3(physRoofPct)
	minSpd, maxSpd := math.MaxFloat64, 0.0
	var sum float64
	var cnt int
	for i := range bucketSpeeds {
		if bucketPhys[i] > 0 {
			sum += bucketPhys[i]
			cnt++
		}
		if bucketSpeeds[i] > 0 {
			if bucketSpeeds[i] < minSpd {
				minSpd = bucketSpeeds[i]
			}
			if bucketSpeeds[i] > maxSpd {
				maxSpd = bucketSpeeds[i]
			}
		}
	}
	if roofPct <= 0 && cnt > 0 {
		roofPct = round3(sum / float64(cnt))
	}
	cliffLow := strings.ToLower(occCliff)
	lowOcc := nRegs >= 168 || strings.Contains(cliffLow, "low occupancy cliff") || strings.Contains(cliffLow, "1 cta/cu")
	var bound string
	switch {
	case nSpills > 0 || strings.Contains(profile, "bound=REGISTER_OR_SRAM_SPILL"):
		bound = "REGISTER_OR_SRAM_SPILL"
	case launchBound || (gpuEventUs > 0 && gpuEventUs < 15.0):
		bound = "LAUNCH_OVERHEAD_BOUND"
	case roofPct >= 75.0:
		bound = "ROOFLINE_SATURATED"
	case roofPct < 55.0 && lowOcc:
		bound = "LOW_OCCUPANCY_UNDERUTILIZED"
	case len(bucketSpeeds) >= 2 && minSpd > 0 && maxSpd/minSpd >= 2.2 && roofPct >= 20.0:
		bound = "VARLEN_TAIL_IMBALANCE"
	case roofPct >= 45.0:
		bound = "MEM_BANDWIDTH_BOUND"
	case gpuEventUs > 0 && roofPct > 0 && roofPct < 20.0:
		bound = "LOW_OCCUPANCY_UNDERUTILIZED"
	}
	return bound, roofPct
}

func TestWhiteboxFormalInvariantsAndScoreReserve(t *testing.T) {
	t.Parallel()
	// 1. C600 hardware profile directional bandwidth ceiling sync & preservation.
	profPath := filepath.Join("..", "..", "hardware", "profiles", "c600-xcore1500.json")
	profRaw, err := os.ReadFile(profPath)
	if err != nil {
		t.Fatalf("read c600 profile: %v", err)
	}
	var rawProf memory.HardwareProfile
	if err := json.Unmarshal(profRaw, &rawProf); err != nil {
		t.Fatalf("unmarshal c600 profile: %v", err)
	}
	merged := rawProf.MergeArchSpec(nil)
	if merged == nil || merged.PureReadBandwidthGBPS == nil || merged.PureWriteBandwidthGBPS == nil {
		t.Fatalf("expected directional bandwidth ceilings on merged c600 ArchSpec, got %+v", merged)
	}
	if math.Abs(*merged.PureReadBandwidthGBPS-981.124) > 1e-3 || math.Abs(*merged.PureWriteBandwidthGBPS-1047.006) > 1e-3 {
		t.Fatalf("unexpected c600 directional ceilings: read=%v write=%v", *merged.PureReadBandwidthGBPS, *merged.PureWriteBandwidthGBPS)
	}

	// 2a. Independent hand-calculated boundary and precedence table for ClassifySubmissionBottleneck.
	// Unlike the randomized cross-check below, every expectation here is specified directly from the contract.
	boundaryCases := []struct {
		name      string
		payload   map[string]any
		wantBound string
		wantRoof  float64
	}{
		{
			name:      "spill_overrides_launch_and_roofline",
			payload:   map[string]any{"n_spills": 1, "launch_bound": true, "gpu_event_us": 5.0, "physical_roofline_pct": 95.0},
			wantBound: "REGISTER_OR_SRAM_SPILL",
			wantRoof:  95.0,
		},
		{
			name:      "launch_bound_strictly_below_15us",
			payload:   map[string]any{"gpu_event_us": 14.999, "physical_roofline_pct": 85.0},
			wantBound: "LAUNCH_OVERHEAD_BOUND",
			wantRoof:  85.0,
		},
		{
			name:      "exact_15us_not_launch_bound_hits_roofline_saturated",
			payload:   map[string]any{"gpu_event_us": 15.0, "physical_roofline_pct": 75.0},
			wantBound: "ROOFLINE_SATURATED",
			wantRoof:  75.0,
		},
		{
			name:      "below_75_high_regs_168_is_low_occupancy",
			payload:   map[string]any{"n_regs": 168, "physical_roofline_pct": 54.999},
			wantBound: "LOW_OCCUPANCY_UNDERUTILIZED",
			wantRoof:  54.999,
		},
		{
			name:      "regs_167_at_54_999_is_mem_bandwidth_not_low_occupancy",
			payload:   map[string]any{"n_regs": 167, "physical_roofline_pct": 54.999},
			wantBound: "MEM_BANDWIDTH_BOUND",
			wantRoof:  54.999,
		},
		{
			name: "varlen_tail_imbalance_requires_ratio_2_2_and_roof_ge_20",
			payload: map[string]any{
				"physical_roofline_pct": 20.0,
				"buckets": []map[string]any{
					{"bucket": "B0", "speedup_vs_root": 1.0, "physical_roofline_pct": 20.0},
					{"bucket": "B1", "speedup_vs_root": 2.2, "physical_roofline_pct": 20.0},
				},
			},
			wantBound: "VARLEN_TAIL_IMBALANCE",
			wantRoof:  20.0,
		},
		{
			name: "bucket_mean_fallback_when_top_roof_zero",
			payload: map[string]any{
				"physical_roofline_pct": 0.0,
				"buckets": []map[string]any{
					{"bucket": "B0", "speedup_vs_root": 1.0, "physical_roofline_pct": 40.0},
					{"bucket": "B1", "speedup_vs_root": 1.0, "physical_roofline_pct": 50.0},
				},
			},
			wantBound: "MEM_BANDWIDTH_BOUND",
			wantRoof:  45.0,
		},
		{
			name:      "sub_20_roof_with_gpu_event_is_low_occupancy",
			payload:   map[string]any{"gpu_event_us": 50.0, "physical_roofline_pct": 19.999},
			wantBound: "LOW_OCCUPANCY_UNDERUTILIZED",
			wantRoof:  19.999,
		},
		{
			name:      "empty_metrics_classify_as_unknown",
			payload:   map[string]any{},
			wantBound: "",
			wantRoof:  0.0,
		},
	}
	for _, bc := range boundaryCases {
		raw, err := json.Marshal(bc.payload)
		if err != nil {
			t.Fatalf("%s: marshal: %v", bc.name, err)
		}
		gotBound, gotRoof, _ := ClassifySubmissionBottleneck(string(raw))
		if gotBound != bc.wantBound || math.Abs(gotRoof-bc.wantRoof) > 1e-9 {
			t.Fatalf("boundary %s: got (%q, %.3f), want (%q, %.3f)", bc.name, gotBound, gotRoof, bc.wantBound, bc.wantRoof)
		}
	}

	// 2b. Randomized 2,000-point cross-check between ClassifySubmissionBottleneck and the 7-rule reference lattice.
	rng := rand.New(rand.NewSource(20261229))
	cliffs := []string{"", "ok: 2 CTA/CU", "LOW OCCUPANCY CLIFF: 33 KiB -> 1 CTA/CU", "1 cta/cu limit"}
	profiles := []string{"", "bound=MEM_BANDWIDTH_BOUND", "bound=REGISTER_OR_SRAM_SPILL"}
	roofChoices := []float64{0, 7.1, 19.999, 20.0, 44.999, 45.0, 54.999, 55.0, 74.999, 75.0, 92.4}
	gpuChoices := []float64{0, 8.5, 14.999, 15.0, 85.0}
	spillChoices := []int{0, 0, 0, 16, 1620}
	regChoices := []int{0, 32, 167, 168, 216}

	for i := 0; i < 2000; i++ {
		nSpills := spillChoices[rng.Intn(len(spillChoices))]
		nRegs := regChoices[rng.Intn(len(regChoices))]
		occCliff := cliffs[rng.Intn(len(cliffs))]
		prof := profiles[rng.Intn(len(profiles))]
		gpuUs := gpuChoices[rng.Intn(len(gpuChoices))]
		physRoof := roofChoices[rng.Intn(len(roofChoices))]
		launchBound := rng.Intn(6) == 0

		nBuckets := rng.Intn(4)
		bSpeeds := make([]float64, nBuckets)
		bPhys := make([]float64, nBuckets)
		type bRow struct {
			Bucket              string  `json:"bucket"`
			SpeedupVsRoot       float64 `json:"speedup_vs_root"`
			PhysicalRooflinePct float64 `json:"physical_roofline_pct"`
		}
		var rows []bRow
		for b := 0; b < nBuckets; b++ {
			bSpeeds[b] = math.Round((0.5+rng.Float64()*20.0)*100) / 100
			bPhys[b] = roofChoices[rng.Intn(len(roofChoices))]
			rows = append(rows, bRow{
				Bucket:              fmt.Sprintf("B%d", b),
				SpeedupVsRoot:       bSpeeds[b],
				PhysicalRooflinePct: bPhys[b],
			})
		}

		payload, err := json.Marshal(map[string]any{
			"n_spills":              nSpills,
			"n_regs":                nRegs,
			"occupancy_cliff":       occCliff,
			"profile":               prof,
			"gpu_event_us":          gpuUs,
			"physical_roofline_pct": physRoof,
			"launch_bound":          launchBound,
			"buckets":               rows,
		})
		if err != nil {
			t.Fatalf("marshal case %d: %v", i, err)
		}
		gotBound, gotRoof, _ := ClassifySubmissionBottleneck(string(payload))
		wantBound, wantRoof := formalBottleneckSpec(nSpills, nRegs, occCliff, prof, gpuUs, physRoof, launchBound, bSpeeds, bPhys)
		if gotBound != wantBound || math.Abs(gotRoof-wantRoof) > 1e-9 {
			t.Fatalf("case %d mismatch: got (%q, %.3f) want (%q, %.3f) payload=%s", i, gotBound, gotRoof, wantBound, wantRoof, string(payload))
		}
	}

	// 3. Score reserve & lock-wait net duration invariants across 500 randomized submission sequences.
	t0 := time.Date(2026, 12, 29, 0, 0, 0, 0, time.UTC)
	for trial := 0; trial < 500; trial++ {
		nSubs := 1 + rng.Intn(12)
		subs := make([]store.Submission, 0, nSubs)
		var minAccepted time.Duration
		cur := t0
		for j := 0; j < nSubs; j++ {
			wallMs := int64(5000 + rng.Intn(60000))
			lockMs := int64(rng.Intn(int(wallMs + 2000)))
			purp := campaign.PurposeQuick
			if rng.Intn(2) == 0 {
				purp = campaign.PurposeScore
			}
			state := store.SubmissionDone
			if rng.Intn(5) == 0 {
				state = store.SubmissionVoid
			}
			acc := purp == campaign.PurposeScore && state == store.SubmissionDone && rng.Intn(2) == 0
			resBytes, _ := json.Marshal(map[string]any{"accepted": acc})
			sub := store.Submission{
				ID:                fmt.Sprintf("s%02d", j+1),
				Purpose:           purp,
				State:             state,
				StartedAt:         cur.Format(time.RFC3339Nano),
				FinishedAt:        cur.Add(time.Duration(wallMs) * time.Millisecond).Format(time.RFC3339Nano),
				GPULockWaitMillis: lockMs,
				ResultJSON:        string(resBytes),
			}
			cur = cur.Add(time.Duration(wallMs+100) * time.Millisecond)
			subs = append(subs, sub)

			netDur := evalDuration(sub)
			wantNet := time.Duration(max(int64(0), wallMs-lockMs)) * time.Millisecond
			if netDur != wantNet {
				t.Fatalf("trial %d sub %d evalDuration=%v want %v", trial, j, netDur, wantNet)
			}
			if acc && netDur > 0 && (minAccepted == 0 || netDur < minAccepted) {
				minAccepted = netDur
			}
		}
		gotFastest := fastestAcceptedScore(subs)
		if gotFastest != minAccepted {
			t.Fatalf("trial %d fastestAcceptedScore=%v want %v", trial, gotFastest, minAccepted)
		}
		left := time.Duration(rng.Intn(80000)) * time.Millisecond
		resv := scoreReserve{left: left, score: gotFastest}
		wantTooLate := minAccepted > 0 && left < minAccepted
		if resv.tooLate() != wantTooLate {
			t.Fatalf("trial %d tooLate=%v want %v (left=%v fastest=%v)", trial, resv.tooLate(), wantTooLate, left, gotFastest)
		}
	}

	// 4. parentDelta noise-band (<5% on quick) and spill-reduction paradox invariants.
	subs := []store.Submission{
		{ID: "s01", Purpose: campaign.PurposeQuick, State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_FASTER","n_regs":128,"n_spills":640,"parent_speedup":1.20}`},
		{ID: "s02", ParentID: "s01", Purpose: campaign.PurposeQuick, State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_FASTER","n_regs":120,"n_spills":320,"parent_speedup":1.02}`},
		{ID: "s03", ParentID: "s01", Purpose: campaign.PurposeQuick, State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_SLOWER_THAN_PARENT","n_regs":96,"n_spills":0,"parent_speedup":0.84}`},
	}
	dNoise := parentDelta(subs[1], subs)
	if !strings.Contains(dNoise, "shows no effect yet") {
		t.Fatalf("expected <5%% quick noise band note, got %q", dNoise)
	}
	dParadox := parentDelta(subs[2], subs)
	if !strings.Contains(dParadox, "cost more than the spills did") {
		t.Fatalf("expected spill-down slowdown paradox note, got %q", dParadox)
	}
}
