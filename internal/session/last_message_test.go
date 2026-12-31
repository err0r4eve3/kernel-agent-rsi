package session

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestLastAgentMessageSaysWhyASessionFailed(t *testing.T) {
	t.Parallel()
	for name, tc := range map[string]struct{ log, want string }{
		"claude result": {`{"type":"system"}` + "\n" + `{"type":"result","is_error":true,"result":"Not logged in"}`, "Not logged in"},
		"claude text": {`{"type":"assistant","message":{"content":[{"type":"text","text":"Not logged in"}]}}` + "\n" +
			`{"type":"result","terminal_reason":"api_error"}`, "Not logged in"},
		"codex error": {`{"type":"turn.failed","error":{"message":"stream disconnected"}}`, "stream disconnected"},
		"plain text":  {"error: unknown option\n\n", "error: unknown option"},
		"no text":     {`{"type":"system"}`, ""},
		"cut event":   {strings.Repeat("x", 10) + "\n" + `{"result":"late"}` + "\n" + `{"half":`, "late"},
	} {
		p := filepath.Join(t.TempDir(), "001.log")
		if err := os.WriteFile(p, []byte(tc.log), 0o644); err != nil {
			t.Fatal(err)
		}
		if got := lastAgentMessage(p); got != tc.want {
			t.Errorf("%s: got %q, want %q", name, got, tc.want)
		}
	}
}

// The server of a managed session runs in the workspace of the agent, not in the directory of the launcher.
func TestManagedServerGetsTheSharedDataset(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	t.Setenv(store.SharedDatasetEnv, "")
	t.Setenv(store.HomeEnv, "")
	if v, ok := managedMCPEnv()[store.SharedDatasetEnv]; ok {
		t.Fatalf("no dataset exists, got %q", v)
	}
	home := filepath.Join(dir, "home")
	t.Setenv(store.HomeEnv, home)
	var want []string
	// A project gets a dataset of its own with its first finished campaign. It must not hide the installed one.
	for _, base := range []string{dir, home} {
		ds := filepath.Join(base, store.DefaultRuntimeDir, "dataset")
		if err := os.MkdirAll(ds, 0o755); err != nil {
			t.Fatal(err)
		}
		want = append(want, ds)
		got := filepath.SplitList(managedMCPEnv()[store.SharedDatasetEnv])
		if len(got) != len(want) {
			t.Fatalf("got %q, want %q", got, want)
		}
		for i := range want {
			gi, err := os.Stat(got[i])
			if err != nil || !filepath.IsAbs(got[i]) {
				t.Fatalf("got %q: %v", got[i], err)
			}
			if wi, _ := os.Stat(want[i]); !os.SameFile(gi, wi) {
				t.Fatalf("got %q, want %q", got, want)
			}
		}
	}
	t.Setenv(store.SharedDatasetEnv, "none")
	if got := managedMCPEnv()[store.SharedDatasetEnv]; got != "none" {
		t.Fatalf("a control arm must keep the dataset off, got %q", got)
	}
}

func TestLastMessageSkipsTheCutEvent(t *testing.T) {
	p := filepath.Join(t.TempDir(), "001.log")
	log := `{"item":{"output":"` + strings.Repeat("secret file content ", lastMessageTail/10) + `"}}` + "\n" + `{"type":"turn.completed"}` + "\n"
	if err := os.WriteFile(p, []byte(log), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := lastAgentMessage(p); got != "" {
		t.Fatalf("got %q, a piece of a tool result", got)
	}
}
