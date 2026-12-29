package funnel

import "github.com/err0r4eve3/kernel-agent-rsi/internal/harness"

// screenMicroT1 runs millisecond-scale operator formal preconditions and micro-counterexamples
// before launching full-shape T1/T2 GPU evaluations.
func (s *screenRun) screenMicroT1() (bool, error) {
	cfg, rep := &s.cfg, &s.rep
	if cfg.CompileOnly || cfg.OperatorContract == nil {
		return false, nil
	}
	mrep, err := harness.RunMicroCounterexamples(cfg.Ctx, cfg.OperatorContract.WithInterpreter(cfg.Adapter.Python()), cfg.ControlPath, cfg.CandidatePath, s.cacheRoot)
	if err != nil {
		return false, err
	}
	if !mrep.Passed {
		s.t1Rejected = true
		rep.StageReached = "T1_MICRO"
		rep.ErrorStage = "check"
		rep.MicroFailure = &mrep
		rep.PromotionStats.T1Incorrect = 1
		rep.PromotionStats.T1MicroRejected = 1
		rep.Reason = mrep.SummaryLine()
		rep.DiagnosticTrace = mrep.SummaryLine()
		recordEpisodeIfEnabled(cfg, rep, string(s.ctrlBytes), string(s.candBytes), nil)
		return true, nil
	}
	return false, nil
}
