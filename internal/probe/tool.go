package probe

import (
	"context"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// runTool runs a short command that only reads the state of this machine or of a remote host. Such a command needs
// nothing but the inherited environment, and it always has a time limit.
func runTool(ctx context.Context, timeout time.Duration, argv ...string) (proc.RunResult, error) {
	return proc.RunIsolated(ctx, proc.RunOptions{Command: argv, Timeout: timeout})
}
