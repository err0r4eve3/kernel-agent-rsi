package runner

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestLocalJobDoesNotSeeSecrets(t *testing.T) {
	t.Setenv("KARSI_LLM_API_KEY", "dummy")
	dir := t.TempDir()
	if _, err := Prepare(dir, "j", []string{"/bin/sh", "-c", "printf %s \"${KARSI_LLM_API_KEY:-none}\" > out"}, nil, []string{"out"}, "local", "", "", ""); err != nil {
		t.Fatal(err)
	}
	if _, err := Start(dir); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 200; i++ {
		if _, err := os.Stat(filepath.Join(dir, "exit_code")); err == nil {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	b, err := os.ReadFile(filepath.Join(dir, "work", "out"))
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != "none" {
		t.Fatalf("job read the secret: %q", b)
	}
}
