package funnel

import (
	"fmt"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

// controlCall classifies a failed control measurement: without a working control there is
// no verdict, so it is never the candidate's fault.
func (s *screenRun) controlCall(err error) error {
	if err == nil || s.cfg.Ctx.Err() != nil {
		return err
	}
	return fmt.Errorf("%w: control measurement failed: %w", adapter.ErrInfra, err)
}
