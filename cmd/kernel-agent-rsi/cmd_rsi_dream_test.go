package main

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestRSIDreamApplyNeedsReplayAndKeepsGeneratedRunID(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	for _, tc := range []struct {
		verdict string
		applied bool
	}{{"GAIN", true}, {"NOISY", false}} {
		dir := filepath.Join(t.TempDir(), "memory")
		st, err := memory.Open(dir, vc)
		if err != nil {
			t.Fatal(err)
		}
		defer st.Close()
		if _, err := st.AppendEpisode(memory.EpisodeInput{ID: "ep-1", Family: "vec4", Verdict: tc.verdict, Summary: "vec4 coalescing"}); err != nil {
			t.Fatal(err)
		}
		// No --run-id and no --cases.
		err = dispatch([]string{"rsi", "dream", "--root", dir, "--apply"})
		if tc.applied && err != nil {
			t.Fatalf("%s: %v", tc.verdict, err)
		}
		if !tc.applied && (err == nil || !strings.Contains(err.Error(), "no usable replay")) {
			t.Fatalf("%s: err = %v", tc.verdict, err)
		}
		names, _, _ := st.ListNotes()
		if got := len(names) > 0; got != tc.applied {
			t.Fatalf("%s: live notes %v", tc.verdict, names)
		}
	}
}
