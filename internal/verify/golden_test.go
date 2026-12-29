package verify

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type goldenFile struct {
	Schema       string `json:"schema"`
	VerdictCases []struct {
		Name                 string         `json:"name"`
		Options              VerdictOptions `json:"options"`
		Row                  map[string]any `json:"row"`
		ExpectedVerdict      string         `json:"expected_verdict"`
		ExpectedReasonSubstr string         `json:"expected_reason_substr"`
	} `json:"verdict_cases"`
	UQCRC map[string]struct {
		Alpha     float64 `json:"alpha"`
		NSamples  int     `json:"n_samples"`
		GridLen   int     `json:"grid_len"`
		ExpectedK int     `json:"expected_k"`
	} `json:"uq_crc"`
	UQEarlyStop []struct {
		Name            string        `json:"name"`
		Lambda          *float64      `json:"lambda"`
		KMin            int           `json:"k_min"`
		Delta           float64       `json:"delta"`
		Rule            string        `json:"rule"`
		Pairs           [][2]*float64 `json:"pairs"`
		ExpectedStopped bool          `json:"expected_stopped"`
		ExpectedStopAt  *int          `json:"expected_stop_at"`
	} `json:"uq_early_stop"`
	UQMonitorLoss []struct {
		Name            string    `json:"name"`
		Alpha           float64   `json:"alpha"`
		Delta           float64   `json:"delta"`
		Losses          []float64 `json:"losses"`
		ExpectedAlarmed bool      `json:"expected_alarmed"`
	} `json:"uq_monitor_loss"`
	OracleByteFloor []struct {
		Name               string  `json:"name"`
		MeasuredUs         float64 `json:"measured_us"`
		RequiredBytes      uint64  `json:"required_bytes"`
		CopyBandwidthGbps  float64 `json:"copy_bandwidth_gbps"`
		LaunchFloorUs      float64 `json:"launch_floor_us"`
		Tolerance          float64 `json:"tolerance"`
		ExpectedSuspicious bool    `json:"expected_suspicious"`
	} `json:"oracle_byte_floor"`
	OracleRoofline []struct {
		Name               string  `json:"name"`
		MeasuredUs         float64 `json:"measured_us"`
		Flops              float64 `json:"flops"`
		Bytes              float64 `json:"bytes"`
		PeakGflops         float64 `json:"peak_gflops"`
		BandwidthGbps      float64 `json:"bandwidth_gbps"`
		LaunchUs           float64 `json:"launch_us"`
		ExpectedSuspicious bool    `json:"expected_suspicious"`
	} `json:"oracle_roofline"`
	LintKernel []struct {
		Name           string   `json:"name"`
		Source         string   `json:"source"`
		ExpectedPassed bool     `json:"expected_passed"`
		ExpectedRules  []string `json:"expected_rules"`
	} `json:"lint_kernel"`
}

func TestGoldenVectorsViaGoIPC(t *testing.T) {
	path := filepath.Join("..", "..", "testdata", "golden_vectors.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read golden_vectors.json: %v", err)
	}
	var g goldenFile
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden_vectors.json: %v", err)
	}
	if g.Schema != "karsi-golden/v1" {
		t.Fatalf("unexpected schema: %s", g.Schema)
	}
	if len(g.VerdictCases) == 0 || len(g.UQCRC) == 0 || len(g.UQEarlyStop) == 0 ||
		len(g.UQMonitorLoss) == 0 || len(g.OracleByteFloor) == 0 ||
		len(g.OracleRoofline) == 0 || len(g.LintKernel) == 0 {
		t.Fatalf("golden vector groups must all be non-empty: verdicts=%d crc=%d early=%d monitor=%d bytefloor=%d roofline=%d lint=%d",
			len(g.VerdictCases), len(g.UQCRC), len(g.UQEarlyStop), len(g.UQMonitorLoss),
			len(g.OracleByteFloor), len(g.OracleRoofline), len(g.LintKernel))
	}

	c, err := NewClient("")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer c.Close()

	// 1. Verdicts
	for _, tc := range g.VerdictCases {
		res, err := c.Verdict([]any{tc.Row}, tc.Options)
		if err != nil {
			t.Fatalf("verdict %s error: %v", tc.Name, err)
		}
		if len(res.Verdicts) != 1 || res.Verdicts[0].Verdict != tc.ExpectedVerdict {
			t.Fatalf("verdict %s mismatch: got %+v want %s", tc.Name, res.Verdicts, tc.ExpectedVerdict)
		}
		if tc.ExpectedReasonSubstr != "" {
			matched := false
			for _, r := range res.Verdicts[0].Reasons {
				if strings.Contains(r, tc.ExpectedReasonSubstr) {
					matched = true
					break
				}
			}
			if !matched {
				t.Fatalf("verdict %s reasons %v missing expected substring %q", tc.Name, res.Verdicts[0].Reasons, tc.ExpectedReasonSubstr)
			}
		}
	}

	// 2. CRC
	for name, tc := range g.UQCRC {
		losses := make([][]float64, tc.NSamples)
		for i := range losses {
			losses[i] = make([]float64, tc.GridLen)
		}
		res, err := c.CalibrateCRC(losses, tc.Alpha, false, 42)
		if err != nil {
			t.Fatalf("crc %s error: %v", name, err)
		}
		if int(res["k"].(float64)) != tc.ExpectedK {
			t.Fatalf("crc %s mismatch: got %v want %d", name, res["k"], tc.ExpectedK)
		}
	}

	// 3. Early stop
	for _, tc := range g.UQEarlyStop {
		res, err := c.EarlyStop(tc.Lambda, tc.KMin, tc.Delta, tc.Rule, nil, tc.Pairs)
		if err != nil {
			t.Fatalf("early_stop %s error: %v", tc.Name, err)
		}
		if res.Stopped != tc.ExpectedStopped {
			t.Fatalf("early_stop %s stopped mismatch: got %v want %v", tc.Name, res.Stopped, tc.ExpectedStopped)
		}
		if (res.StopAt == nil) != (tc.ExpectedStopAt == nil) || (res.StopAt != nil && *res.StopAt != *tc.ExpectedStopAt) {
			t.Fatalf("early_stop %s stop_at mismatch: got %v want %v", tc.Name, res.StopAt, tc.ExpectedStopAt)
		}
	}

	// 4. Monitor loss
	for _, tc := range g.UQMonitorLoss {
		res, err := c.MonitorLoss(tc.Losses, tc.Alpha, tc.Delta)
		if err != nil {
			t.Fatalf("monitor_loss %s error: %v", tc.Name, err)
		}
		if res.Alarmed != tc.ExpectedAlarmed {
			t.Fatalf("monitor_loss %s alarmed mismatch: got %v want %v", tc.Name, res.Alarmed, tc.ExpectedAlarmed)
		}
	}

	// 5. Byte floor & roofline
	for _, tc := range g.OracleByteFloor {
		res, err := c.ByteFloor(tc.MeasuredUs, tc.RequiredBytes, tc.CopyBandwidthGbps, tc.LaunchFloorUs, tc.Tolerance)
		if err != nil {
			t.Fatalf("byte_floor %s error: %v", tc.Name, err)
		}
		if res.Suspicious != tc.ExpectedSuspicious {
			t.Fatalf("byte_floor %s suspicious mismatch: got %v want %v", tc.Name, res.Suspicious, tc.ExpectedSuspicious)
		}
	}
	for _, tc := range g.OracleRoofline {
		res, err := c.Roofline(tc.MeasuredUs, tc.Flops, tc.Bytes, tc.PeakGflops, tc.BandwidthGbps, tc.LaunchUs)
		if err != nil {
			t.Fatalf("roofline %s error: %v", tc.Name, err)
		}
		if res.Suspicious != tc.ExpectedSuspicious {
			t.Fatalf("roofline %s suspicious mismatch: got %v want %v", tc.Name, res.Suspicious, tc.ExpectedSuspicious)
		}
	}

	// 6. Lint kernel
	for _, tc := range g.LintKernel {
		rep, err := c.LintKernel(tc.Source, nil)
		if err != nil {
			t.Fatalf("lint_kernel %s error: %v", tc.Name, err)
		}
		if rep.Passed != tc.ExpectedPassed {
			t.Fatalf("lint_kernel %s passed mismatch: got %v want %v diags=%+v", tc.Name, rep.Passed, tc.ExpectedPassed, rep.Diagnostics)
		}
		got := make(map[string]bool)
		for _, d := range rep.Diagnostics {
			got[d.RuleID] = true
		}
		for _, wantRule := range tc.ExpectedRules {
			if !got[wantRule] {
				t.Fatalf("lint_kernel %s missing rule %s in %+v", tc.Name, wantRule, rep.Diagnostics)
			}
		}
	}
}
