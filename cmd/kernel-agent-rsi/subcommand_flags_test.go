package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSubcommandsRefuseFlagsTheyDoNotRead(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	for _, args := range [][]string{
		{"memory", "verify", "--query", "x"},
		{"memory", "recall", "--rebuild"},
	} {
		c := (&campaignFixture{t: t, dir: dir, bin: testCLIBin(t)}).command(args...)
		if out, err := c.CombinedOutput(); err == nil || !strings.Contains(string(out), "not defined") {
			t.Errorf("%v: %v %s", args, err, out)
		}
	}
}

func TestMemoryVerifyChangesNothing(t *testing.T) {
	t.Parallel()
	f := &campaignFixture{t: t, dir: t.TempDir(), bin: testCLIBin(t)}
	f.verify, _ = filepath.Abs("../../target/release/karsi-verify")
	root := filepath.Join(f.dir, "mem")
	if out, err := f.command("memory", "append", "--root", root, "--id", "e1", "--family", "tiling", "--verdict", "GAIN", "--summary", "s").CombinedOutput(); err != nil {
		t.Fatalf("%v %s", err, out)
	}
	snapshot := func() string {
		var b strings.Builder
		_ = filepath.WalkDir(root, func(p string, d os.DirEntry, _ error) error {
			if fi, err := d.Info(); err == nil && !d.IsDir() {
				b.WriteString(p + " " + fi.ModTime().String() + "\n")
			}
			return nil
		})
		return b.String()
	}
	before := snapshot()
	if out, err := f.command("memory", "verify", "--root", root).CombinedOutput(); err != nil {
		t.Fatalf("%v %s", err, out)
	}
	if after := snapshot(); after != before {
		t.Errorf("verify wrote files:\nbefore\n%s\nafter\n%s", before, after)
	}
}
