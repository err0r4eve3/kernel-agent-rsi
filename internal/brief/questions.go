package brief

// QuestionContext summarizes the current search state to select at most one
// concise KernelSeek-style diagnostic question for the dynamic brief tail.
type QuestionContext struct {
	PlateauTurns          int
	RepeatedFailFamily    string
	RepeatedFailCount     int
	HasRegisterOrOccFloor bool
	HasTailRegression     bool
	HasAnomalySpeedup     bool
}

// SelectDiagnosticQuestion returns one short hypothesis-driving question (10-35 tokens)
// when a known stagnation or verification trigger fires, or "" otherwise.
// Never place the output in StaticPrefix so KV prefix cache hits stay intact.
func SelectDiagnosticQuestion(ctx QuestionContext) string {
	switch {
	case ctx.HasAnomalySpeedup:
		return "Is the win I just measured larger than the noise of this GPU at this moment, and does it hold on the other regimes?"
	case ctx.HasTailRegression:
		return "What do the losing scenarios share by cause, and should the losing regime have its own kernel instead of a flag?"
	case ctx.HasRegisterOrOccFloor:
		return "Is this really a register floor? Which single stage has the largest excess over its budget, and why?"
	case ctx.RepeatedFailCount >= 2:
		return "Of the gaps and fixes I am listing, which have I already tried in this campaign, and why did they fail?"
	case ctx.PlateauTurns >= 2:
		return "Which bound binds on this scenario (bandwidth, MMA, SFU, shared-memory, issue slots, launch), and what fraction do we reach?"
	default:
		return ""
	}
}
