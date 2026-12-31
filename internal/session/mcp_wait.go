package session

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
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
	mcpEnv := map[string]string{
		managedMCPMaxWaitEnv: strconv.Itoa(managedMCPMaxWaitSec),
	}
	if l.IsolateAgentGPU {
		for k, v := range hostGPUEnv() {
			mcpEnv[k] = v
		}
	}
	b, err := json.MarshalIndent(map[string]any{"mcpServers": map[string]any{
		MCPServerName: map[string]any{
			"command": l.Service.WorkerCmd[0],
			"args":    l.MCPArgs(),
			"env":     mcpEnv,
		},
	}}, "", "  ")
	if err != nil {
		return "", err
	}
	if err := proc.WriteFileAtomic(mcpConfig, b, 0o644); err != nil {
		return "", err
	}
	return mcpConfig, nil
}
