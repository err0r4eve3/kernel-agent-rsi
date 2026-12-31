package session

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

const (
	managedMCPMaxWaitEnv     = "KARSI_MCP_MAX_WAIT_SEC"
	managedMCPMaxWaitSec     = 240
	managedMCPToolTimeoutSec = 300
)

// ResolveManagedMCPMaxWait reads KARSI_MCP_MAX_WAIT_SEC for managed MCP servers.
func ResolveManagedMCPMaxWait() time.Duration {
	raw := strings.TrimSpace(os.Getenv(managedMCPMaxWaitEnv))
	if raw == "" {
		return 0
	}
	sec, err := strconv.Atoi(raw)
	if err != nil || sec <= 0 {
		return 0
	}
	return time.Duration(sec) * time.Second
}

// managedMCPEnv gives the settings of the server that an agent session starts. The server runs in the workspace of
// the agent, so a dataset that is found from the directory of the launcher must reach it as an absolute path.
func managedMCPEnv() map[string]string {
	env := map[string]string{managedMCPMaxWaitEnv: strconv.Itoa(managedMCPMaxWaitSec)}
	dirs := store.SharedDatasetDirs()
	for i, dir := range dirs {
		if abs, err := filepath.Abs(dir); err == nil {
			dirs[i] = abs
		}
	}
	if len(dirs) > 0 {
		env[store.SharedDatasetEnv] = strings.Join(dirs, string(os.PathListSeparator))
	} else if named := strings.TrimSpace(os.Getenv(store.SharedDatasetEnv)); named != "" {
		env[store.SharedDatasetEnv] = named // turned off
	}
	return env
}

func (l *Launcher) claudeSessionEnv() []string {
	var env []string
	if l.MaxThinkingTokens > 0 && strings.TrimSpace(os.Getenv("MAX_THINKING_TOKENS")) == "" {
		env = append(env, "MAX_THINKING_TOKENS="+strconv.Itoa(l.MaxThinkingTokens))
	}
	if l.MaxOutputTokens > 0 && strings.TrimSpace(os.Getenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS")) == "" {
		env = append(env, "CLAUDE_CODE_MAX_OUTPUT_TOKENS="+strconv.Itoa(l.MaxOutputTokens))
	}
	if strings.TrimSpace(os.Getenv("MCP_TOOL_TIMEOUT")) == "" {
		env = append(env, fmt.Sprintf("MCP_TOOL_TIMEOUT=%d", managedMCPToolTimeoutSec*1000))
	}
	return env
}

func (l *Launcher) writeWorkerMCPConfig(dir string) (string, error) {
	mcpFile := "mcp.json"
	if l.WorkerID > 0 {
		mcpFile = fmt.Sprintf("mcp-w%d.json", l.WorkerID)
	}
	mcpConfig := filepath.Join(dir, mcpFile)
	mcpEnv := managedMCPEnv()
	if l.IsolateAgentGPU {
		for k, v := range hostGPUEnv() {
			mcpEnv[k] = v
		}
	}
	err := proc.WriteJSON(mcpConfig, map[string]any{"mcpServers": map[string]any{
		MCPServerName: map[string]any{
			"command": l.Service.WorkerCmd[0],
			"args":    l.MCPArgs(),
			"env":     mcpEnv,
		},
	}}, 0o644)
	if err != nil {
		return "", err
	}
	return mcpConfig, nil
}
