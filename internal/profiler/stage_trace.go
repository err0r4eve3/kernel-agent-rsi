package profiler

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// LoadAndAlignStageTrace parses a stage-trace JSON capture (`StageTraceAlignRequest`) and runs
// Rust causal clock-offset envelope & unique_latest producer stall attribution.
func LoadAndAlignStageTrace(c *verify.Client, path string) (*verify.StageTraceAlignReport, error) {
	if c == nil {
		return nil, fmt.Errorf("verifier client is required for stage trace alignment")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read stage trace %q: %w", path, err)
	}
	var req verify.StageTraceAlignRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		return nil, fmt.Errorf("parse stage trace %q: %w", path, err)
	}
	rep, err := c.AlignStageTrace(req)
	if err != nil {
		return nil, err
	}
	return &rep, nil
}

func formatStageTraceLever(b verify.AttributedBlocker) string {
	var action string
	switch b.RecommendedGOSAxis {
	case "S":
		action = "hoist or migrate ready producer earlier in worker FIFO"
	case "G":
		action = "narrow publication granularity or split producer task tile"
	default:
		action = "pipeline/prefetch producer loads or release shared pages earlier"
	}
	return fmt.Sprintf(
		"Stage-trace blocker task=%d (opcode=%d, wait=%.1fus across %d waiter(s), dispatch_slack=%.1fus) -> GOS axis %s: %s",
		b.ProducerTaskID, b.Opcode, b.WaiterOverlapUs, b.WaiterCount, b.InputsReadyBeforeDispatchUs, b.RecommendedGOSAxis, action,
	)
}
