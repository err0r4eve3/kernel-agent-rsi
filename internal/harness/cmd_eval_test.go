package harness

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// The query of a task can be the family name that an agent wrote.
func TestEvalCommandDoesNotRunTheQuery(t *testing.T) {
	dir := t.TempDir()
	mark := filepath.Join(dir, "ran")
	task := HarnessEvalTask{ID: "t1", Query: "x$(touch " + mark + "); touch " + mark + " #"}
	for _, tmpl := range []string{
		`test -n "{query}" && echo '{"score":1}'`,
		`echo {query} >/dev/null; echo '{"score":1}'`,
		`sh -c 'test -n "{query}"' && echo '{"score":1}'`,
	} {
		got, err := NewCommandArmEvaluator(tmpl, 10*time.Second)(t.Context(), "arm", dir, nil, []HarnessEvalTask{task})
		if err != nil || got[0].Score != 1 {
			t.Errorf("%s: %+v, %v", tmpl, got, err)
		}
		if _, err := os.Stat(mark); err == nil {
			t.Fatalf("%s ran the text of the query", tmpl)
		}
	}
}
