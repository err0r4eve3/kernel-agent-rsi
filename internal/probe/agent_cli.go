package probe

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// agentCLIProbeTimeout bounds one `--version` call. A test on a loaded machine raises it.
var agentCLIProbeTimeout = 3 * time.Second

// CheckAgentCLIReadiness probes whether the requested coding agent CLIs (e.g. "claude", "codex")
// are executable and have non-empty auth configuration on the local host without making any
// network or token-consuming LLM call.
func CheckAgentCLIReadiness(ctx context.Context, names []string) map[string]bool {
	out := make(map[string]bool, len(names))
	home, _ := os.UserHomeDir()
	for _, raw := range names {
		name := strings.ToLower(strings.TrimSpace(raw))
		if name == "" {
			continue
		}
		if !hasAgentAuthHint(name, home) {
			out[name] = false
			continue
		}
		pctx, cancel := context.WithTimeout(ctx, agentCLIProbeTimeout)
		res, err := proc.RunIsolated(pctx, proc.RunOptions{
			Command:        []string{name, "--version"},
			Timeout:        agentCLIProbeTimeout,
			TermGrace:      time.Second,
			InheritSecrets: true,
			GuardOrphans:   true,
		})
		cancel()
		out[name] = err == nil && res.ExitCode == 0
	}
	return out
}

func hasAgentAuthHint(name, home string) bool {
	nonEmptyEnv := func(keys ...string) bool {
		for _, k := range keys {
			if strings.TrimSpace(os.Getenv(k)) != "" {
				return true
			}
		}
		return false
	}
	fileExists := func(parts ...string) bool {
		if home == "" {
			return false
		}
		full := filepath.Join(append([]string{home}, parts...)...)
		info, err := os.Stat(full)
		return err == nil && info.Size() > 0
	}
	fileContains := func(substrs []string, parts ...string) bool {
		if home == "" {
			return false
		}
		full := filepath.Join(append([]string{home}, parts...)...)
		raw, err := os.ReadFile(full)
		if err != nil || len(raw) == 0 {
			return false
		}
		txt := string(raw)
		for _, sub := range substrs {
			if strings.Contains(txt, sub) {
				return true
			}
		}
		return false
	}
	switch name {
	case "claude":
		return nonEmptyEnv("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN") ||
			fileExists(".claude", ".credentials.json") ||
			fileContains([]string{`"oauthAccount"`, `"primaryApiKey"`}, ".claude.json")
	case "codex":
		return nonEmptyEnv("OPENAI_API_KEY") ||
			fileExists(".codex", "auth.json") ||
			fileContains([]string{"api_key", "experimental_bearer_token"}, ".codex", "config.toml")
	default:
		return true
	}
}
