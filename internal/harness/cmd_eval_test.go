package harness

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// The query of a task can be the family name that an agent wrote. It must arrive whole, whatever the quotes around it,
// and no shell may run it.
func TestEvalCommandPassesTheQueryAsData(t *testing.T) {
	dir := t.TempDir()
	mark := filepath.Join(dir, "ran")
	task := HarnessEvalTask{ID: "t1", Query: "x$(touch " + mark + "); touch " + mark + " #"}
	for _, tmpl := range []string{
		`test -n "{query}" && echo '{"score":1}'`,
		`echo {query} >/dev/null; echo '{"score":1}'`,
		`sh -c 'test "{query}" = "$KARSI_EVAL_QUERY"' && echo '{"score":1}'`,
		`test '{query}' = "$KARSI_EVAL_QUERY" && echo '{"score":1}'`,
		`test '{arm_dir}/kb: {query}' = "$KARSI_EVAL_ARM_DIR/kb: $KARSI_EVAL_QUERY" && echo '{"score":1}'`,
		`test "it's '{query}'" = "it's '$KARSI_EVAL_QUERY'" && echo '{"score":1}'`,
		`sh -c "test '{query}' = \"\$KARSI_EVAL_QUERY\"" && echo '{"score":1}'`,
		`sh -c "test \"{query}\" = \"\$KARSI_EVAL_QUERY\"" && echo '{"score":1}'`,
		`printf %s t1 | grep -c '{task_id}' >/dev/null && echo '{"score":1}'`,
		`/bin/bash -e -c 'test "{query}" = "$KARSI_EVAL_QUERY"' && echo '{"score":1}'`,
		`eval 'test "{query}" = "$KARSI_EVAL_QUERY"' && echo '{"score":1}'`,
		`sh -c 'test "$1" = "$KARSI_EVAL_QUERY"' _ '{query}' && echo '{"score":1}'`,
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
