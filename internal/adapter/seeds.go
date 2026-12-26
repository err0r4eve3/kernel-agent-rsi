package adapter

// Named seed offsets owned by the framework and injected into every external harness process
// so confirmation runs, second-input probes, and post-benchmark replays never collide.
const (
	// WarmupSeedOffset shifts a case seed for untimed warmup runs.
	WarmupSeedOffset = 31337

	// QueryBSeedOffset shifts a case seed to draw the second input/query set (Set B).
	QueryBSeedOffset = 7919

	// ConfirmSeedOffset shifts the base campaign seed during champion confirmation re-tests.
	// Distinct from QueryBSeedOffset and ReplaySeedOffset by >990,000 so no case ID can collide.
	ConfirmSeedOffset = 1000003

	// ReplaySeedOffset shifts a case seed for the post-benchmark untimed replay inside the
	// timing process after the final timed sample.
	ReplaySeedOffset = 15485863

	EnvWarmupSeedOffset  = "KARSI_WARMUP_SEED_OFFSET"
	EnvQueryBSeedOffset  = "KARSI_QUERY_B_SEED_OFFSET"
	EnvConfirmSeedOffset = "KARSI_CONFIRM_SEED_OFFSET"
	EnvReplaySeedOffset  = "KARSI_REPLAY_SEED_OFFSET"
)
