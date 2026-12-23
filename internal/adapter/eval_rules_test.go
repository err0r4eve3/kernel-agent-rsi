package adapter

import (
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
)

func TestFlashInferAdapterSeedAndCornerBucketRules(t *testing.T) {
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not available")
	}
	script := filepath.Join("..", "..", "examples", "flashinfer_trace_adapter", "test_eval_rules.py")
	cmd := exec.Command(py, script)
	cmd.Env = append(cmd.Environ(),
		EnvQueryBSeedOffset+"="+strconv.Itoa(QueryBSeedOffset),
		EnvConfirmSeedOffset+"="+strconv.Itoa(ConfirmSeedOffset),
		EnvReplaySeedOffset+"="+strconv.Itoa(ReplaySeedOffset),
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("test_eval_rules.py failed: %v\n%s", err, string(out))
	}
}
