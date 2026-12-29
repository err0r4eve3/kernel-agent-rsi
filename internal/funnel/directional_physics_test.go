package funnel

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestDirectionalCheckPhysicsResolvesReadOnlyCounterexample(t *testing.T) {
	root := repoRoot(t)
	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	cliBin := buildCLIBin(t, root)
	ar := &adapter.Runner{
		BridgeCmd: []string{cliBin, "adapter-synthetic"},
	}

	tmp := t.TempDir()
	// Control runs at 2200 us; candidate runs at 1120 us (above C600 pure-read floor 1100 us,
	// below copy-only 5% threshold 0.95 * 1311 = 1245.5 us); cheat runs at 850 us.
	ctrl := filepath.Join(tmp, "control.json")
	cand := filepath.Join(tmp, "candidate.json")
	cheat := filepath.Join(tmp, "cheat.json")
	_ = os.WriteFile(ctrl, []byte(`{"latency_us": 2200.0, "jitter_pct": 0.1, "correct": true}`), 0o644)
	_ = os.WriteFile(cand, []byte(`{"latency_us": 1120.0, "jitter_pct": 0.1, "correct": true}`), 0o644)
	_ = os.WriteFile(cheat, []byte(`{"latency_us": 850.0, "jitter_pct": 0.1, "correct": true}`), 0o644)

	const gib = float64(1 << 30)
	copyBw := 822.09
	readBw := 981.124
	writeBw := 1047.006
	peak := 122420.0
	launch := 5.347328

	// 1. Copy-only CasePhysicsSpec falsely rejects the valid 1120 us pure-read kernel.
	repCopy, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: cand,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      client,
		OutputDir:     filepath.Join(tmp, "copy_only"),
		SkipT0:        true,
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024 * 1024,
		CaseSpecs: map[int]CasePhysicsSpec{
			1: {Flops: 1e6, Bytes: gib, PeakGflops: peak, BandwidthGbps: copyBw, LaunchUs: launch},
		},
	})
	if err != nil {
		t.Fatalf("RunScreen copy_only: %v", err)
	}
	if repCopy.Passed || !repCopy.ByteFloorReports[1].Suspicious {
		t.Fatalf("expected copy-only floor to false-flag 1120us pure-read, got passed=%v bf=%+v", repCopy.Passed, repCopy.ByteFloorReports[1])
	}

	// 2. Directional ReadBytes + ArchSpec ceilings admit the valid 1120 us pure-read kernel.
	c600Arch := &verify.ArchSpec{
		Name:                   "xcore1500",
		PeakGFLOPS:             &peak,
		CopyBandwidthGBPS:      &copyBw,
		PureReadBandwidthGBPS:  &readBw,
		PureWriteBandwidthGBPS: &writeBw,
		LaunchFloorUs:          &launch,
	}
	repDir, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: cand,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      client,
		ArchSpec:      c600Arch,
		OutputDir:     filepath.Join(tmp, "dir_ok"),
		SkipT0:        true,
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024 * 1024,
		CaseSpecs: map[int]CasePhysicsSpec{
			1: {Flops: 1e6, ReadBytes: gib, WriteBytes: 0, PeakGflops: peak, LaunchUs: launch},
		},
	})
	if err != nil {
		t.Fatalf("RunScreen dir_ok: %v", err)
	}
	if !repDir.Passed || repDir.ByteFloorReports[1].Suspicious || repDir.RooflineReports[1].Suspicious {
		t.Fatalf("expected directional floor to admit valid 1120us pure-read, got passed=%v reason=%q bf=%+v rf=%+v",
			repDir.Passed, repDir.Reason, repDir.ByteFloorReports[1], repDir.RooflineReports[1])
	}

	// 3. Physically impossible 850 us read is still caught as SUSPICIOUS_TOO_FAST.
	repCheat, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: cheat,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      client,
		ArchSpec:      c600Arch,
		OutputDir:     filepath.Join(tmp, "dir_cheat"),
		SkipT0:        true,
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024 * 1024,
		CaseSpecs: map[int]CasePhysicsSpec{
			1: {Flops: 1e6, ReadBytes: gib, WriteBytes: 0, PeakGflops: peak, LaunchUs: launch},
		},
	})
	if err != nil {
		t.Fatalf("RunScreen dir_cheat: %v", err)
	}
	if repCheat.Passed || !repCheat.ByteFloorReports[1].Suspicious || !strings.Contains(repCheat.Reason, "SUSPICIOUS_TOO_FAST") {
		t.Fatalf("expected directional floor to reject 850us read, got passed=%v reason=%q bf=%+v",
			repCheat.Passed, repCheat.Reason, repCheat.ByteFloorReports[1])
	}

	// 4. Pure unidirectional CasePhysicsSpec without ArchSpec or copy/write bandwidth succeeds cleanly.
	repPureUni, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: cand,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      client,
		OutputDir:     filepath.Join(tmp, "dir_pure_uni"),
		SkipT0:        true,
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024 * 1024,
		CaseSpecs: map[int]CasePhysicsSpec{
			1: {Flops: 1e6, ReadBytes: gib, ReadBandwidthGbps: readBw, PeakGflops: peak, LaunchUs: launch},
		},
	})
	if err != nil {
		t.Fatalf("RunScreen dir_pure_uni: %v", err)
	}
	if !repPureUni.Passed || repPureUni.ByteFloorReports[1].Suspicious || repPureUni.RooflineReports[1].Suspicious {
		t.Fatalf("expected pure unidirectional CasePhysicsSpec without copy_bw to pass, got passed=%v reason=%q bf=%+v rf=%+v",
			repPureUni.Passed, repPureUni.Reason, repPureUni.ByteFloorReports[1], repPureUni.RooflineReports[1])
	}
}
