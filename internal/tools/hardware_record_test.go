package tools

import (
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// What an agent records without naming a profile must come back from hw_get in the same campaign.
func TestHWRecordIsReadBackForTheCampaignChip(t *testing.T) {
	t.Parallel()
	for arch, wantAlso := range map[string]string{"xcore1020": "ceiling.pure_read_bandwidth_gbps", "sm_100": ""} {
		t.Run(arch, func(t *testing.T) {
			t.Parallel()
			vc, err := verify.NewClient("")
			if err != nil {
				t.Fatal(err)
			}
			defer vc.Close()
			mem, err := memory.Open(filepath.Join(t.TempDir(), "memory"), vc)
			if err != nil {
				t.Fatal(err)
			}
			defer mem.Close()
			reg := NewBuiltinRegistry(BuiltinConfig{Verifier: vc, Memory: mem,
				PublicHardwareDirs: []string{filepath.Join("..", "..", "hardware", "profiles")},
				ScopeResolver: func(string) (CampaignScope, error) {
					return CampaignScope{ArchSpec: &verify.ArchSpec{Name: arch}}, nil
				}})
			for _, args := range []string{
				`{"kind":"finding","category":"cliff","summary":"tile above 40 KB halves occupancy","status":"verified","raw_evidence":"40 KB: 61 us, 32 KB: 30 us"}`,
				`{"kind":"finding","category":"quirk","summary":"an idea without evidence"}`,
			} {
				if res := reg.Dispatch(context.Background(), "hw_record", json.RawMessage(args)); !res.OK {
					t.Fatalf("hw_record: %+v", res)
				} else if !strings.Contains(args, "raw_evidence") && !strings.Contains(res.RawJSON, "Saved as unverified") {
					t.Errorf("the reply does not say that the entry is unverified: %s", res.RawJSON)
				}
			}
			got := reg.Dispatch(context.Background(), "hw_get", json.RawMessage(`{"max_bytes":4000}`))
			for _, want := range []string{"tile above 40 KB", "tentative_entries: 1", wantAlso} {
				if !got.OK || !strings.Contains(got.RawJSON, want) {
					t.Errorf("hw_get lacks %q: %s", want, got.RawJSON)
				}
			}
		})
	}
}

// A record that the tool refuses must leave no evidence episode, and a metric without a value is no measurement of 0.
func TestHWRecordRefusesAnIncompleteRecordBeforeItWrites(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	mem, err := memory.Open(filepath.Join(t.TempDir(), "memory"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	reg := NewBuiltinRegistry(BuiltinConfig{Verifier: vc, Memory: mem})
	for _, args := range []string{
		`{"profile_id":"gpu","kind":"metric","key":"ceiling.copy_bandwidth_gbps","status":"verified","raw_evidence":"bw"}`,
		`{"profile_id":"gpu","kind":"metric","value":8,"status":"verified","raw_evidence":"bw"}`,
		`{"profile_id":"gpu","kind":"finding","category":"cliff","status":"verified","raw_evidence":"bw"}`,
		`{"profile_id":"gpu","kind":"note","summary":"x","status":"verified","raw_evidence":"bw"}`,
	} {
		if res := reg.Dispatch(context.Background(), "hw_record", json.RawMessage(args)); res.OK {
			t.Errorf("accepted %s: %s", args, res.RawJSON)
		}
	}
	eps, err := mem.ListEpisodes()
	if err != nil || len(eps) != 0 {
		t.Errorf("refused records left %d episodes (%v)", len(eps), err)
	}
}
