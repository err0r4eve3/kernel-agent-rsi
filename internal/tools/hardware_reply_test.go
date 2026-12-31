package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// max_bytes limits the whole reply, and the size that the reply names does return the profile.
func TestHWGetKeepsItsLimitAndNamesTheRest(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	mem, err := memory.Open(t.TempDir(), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	reg := NewBuiltinRegistry(BuiltinConfig{
		Verifier: vc, Memory: mem, PublicHardwareDirs: []string{filepath.Join("..", "..", "hardware", "profiles")},
		ScopeResolver: func(string) (CampaignScope, error) {
			return CampaignScope{ArchSpec: &verify.ArchSpec{Name: "xcore1020"}}, nil
		},
	})
	get := func(args string) string {
		t.Helper()
		res := reg.Dispatch(context.Background(), "hw_get", json.RawMessage(args))
		if !res.OK {
			t.Fatalf("hw_get(%s): %s", args, res.Error)
		}
		return res.RawJSON
	}
	if got := get(`{}`); !strings.Contains(got, "n260-xcore1020") {
		t.Errorf("the default is not the campaign's chip: %s", got)
	}
	for _, arch := range []string{"xcore1500", "gfx1100", "sm_80", "xcore1020"} {
		for _, limit := range []int{400, 700, 1200, 5000} {
			got := get(fmt.Sprintf(`{"arch":%q,"max_bytes":%d}`, arch, limit))
			if len(got) > limit {
				t.Errorf("%s: %d bytes for max_bytes=%d", arch, len(got), limit)
			}
		}
		var rep struct {
			Omitted string `json:"profile_omitted"`
			Summary string `json:"summary"`
		}
		if err := json.Unmarshal([]byte(get(fmt.Sprintf(`{"arch":%q}`, arch))), &rep); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(rep.Summary, "- [") || !strings.Contains(rep.Summary, "ceiling.") {
			t.Errorf("%s: the summary lacks findings or limits:\n%s", arch, rep.Summary)
		}
		var need int
		if _, err := fmt.Sscanf(rep.Omitted, "max_bytes=%d", &need); err != nil {
			t.Fatalf("%s: %q names no size", arch, rep.Omitted)
		}
		if got := get(fmt.Sprintf(`{"arch":%q,"max_bytes":%d}`, arch, need)); !strings.Contains(got, `"profile":{`) {
			t.Errorf("%s: max_bytes=%d does not return the profile", arch, need)
		}
	}
	if got := get(`{"arch":"all"}`); !strings.Contains(got, "nvidia-a100-sm80") || len(got) > 2000 {
		t.Errorf("the index has %d bytes: %s", len(got), got)
	}
	if got := get(`{"arch":"sm_120"}`); !strings.Contains(got, `"found":false`) || !strings.Contains(got, "rx7900xtx-gfx1100") {
		t.Errorf("a miss does not say what exists: %s", got)
	}
}
