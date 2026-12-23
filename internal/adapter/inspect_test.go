package adapter

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func inspectRunner(t *testing.T, cmd []string) *Runner {
	t.Helper()
	path := filepath.Join(t.TempDir(), "spec.json")
	b, err := json.Marshal(CmdAdapterSpec{BenchCmd: []string{"true"}, InspectCmd: cmd})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return &Runner{BridgeCmd: []string{"self", "adapter-cmd", "--spec", path}}
}

func TestInspectWorkloads(t *testing.T) {
	ctx := context.Background()
	print := func(s string) []string { return []string{"/bin/sh", "-c", `printf '%s' "$1"`, "sh", s} }

	rep, err := inspectRunner(t, print(`{"cases":[{"case":3,"tensors":[{"name":"ptr","shape":[5],"dtype":"int64","stride":[1],"numel":5,"valid_fraction":0.8,"row_length":{"max":9}}]}]}`)).InspectWorkloads(ctx, []int{3}, 10*time.Second)
	if err != nil || !rep.Available || *rep.Cases[0].Tensors[0].ValidFraction != 0.8 || rep.Cases[0].Tensors[0].RowLength["max"] != 9 {
		t.Fatalf("rep=%+v err=%v", rep, err)
	}

	rep, err = inspectRunner(t, nil).InspectWorkloads(ctx, []int{3}, 10*time.Second)
	if err != nil || rep.Available || rep.Note != NoWorkloadData {
		t.Fatalf("unsupported adapter: rep=%+v err=%v", rep, err)
	}

	for name, cmd := range map[string][]string{
		"failure":      {"/bin/sh", "-c", "exit 3"},
		"bad json":     print("oops"),
		"missing case": print(`{"cases":[]}`),
	} {
		if _, err := inspectRunner(t, cmd).InspectWorkloads(ctx, []int{3}, 10*time.Second); !errors.Is(err, ErrInfra) {
			t.Errorf("%s: err=%v, want ErrInfra", name, err)
		}
	}
}
