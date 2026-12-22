package runner

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestLocalJobCredentials(t *testing.T) {
	t.Setenv("KARSI_LLM_API_KEY", "dummy-value")
	run := func() (out, log string) {
		dir := t.TempDir()
		if _, err := Prepare(dir, "j", []string{"/bin/sh", "-c", "printf %s \"${KARSI_LLM_API_KEY:-none}\" > out"}, nil, []string{"out"}, "local", "", "", ""); err != nil {
			t.Fatal(err)
		}
		if _, err := Start(dir); err != nil {
			t.Fatal(err)
		}
		if _, err := Follow(dir, 20*time.Second, 20*time.Millisecond); err != nil {
			t.Fatal(err)
		}
		b, err := os.ReadFile(filepath.Join(dir, "work", "out"))
		if err != nil {
			t.Fatal(err)
		}
		l, _ := os.ReadFile(filepath.Join(dir, "job.log"))
		return string(b), string(l)
	}
	out, log := run()
	if out != "none" {
		t.Fatalf("job read the secret: %q", out)
	}
	if !strings.Contains(log, "KARSI_LLM_API_KEY") || !strings.Contains(log, JobPassthroughEnv) || strings.Contains(log, "dummy-value") {
		t.Fatalf("the log must name the variable and the setting, never the value: %q", log)
	}
	t.Setenv(JobPassthroughEnv, "OTHER, KARSI_LLM_API_KEY")
	if out, log = run(); out != "dummy-value" || strings.Contains(log, "KARSI_LLM_API_KEY") {
		t.Fatalf("a listed variable must reach the job: out=%q log=%q", out, log)
	}
}
