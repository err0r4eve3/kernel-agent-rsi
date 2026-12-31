package datarsi

import (
	"context"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// Board status codes ordered for zero-effort visual triage.
const (
	BoardStatusRunning   = "RUNNING"
	BoardStatusStall     = "STALL"
	BoardStatusFlip      = "FLIP"
	BoardStatusConfirmed = "CONFIRMED"
	BoardStatusDone      = "DONE"
	BoardStatusIdle      = "IDLE"
)

// BoardSuite holds the low-attention dashboard model across one or more SQLite ledgers.
type BoardSuite struct {
	Schema    string          `json:"schema"`
	Generated string          `json:"generated_at"`
	Rollup    BoardRollup     `json:"rollup"`
	Campaigns []CampaignBoard `json:"campaigns"`
	RSI       *RSIBoard       `json:"rsi,omitempty"` // set by top --rsi; replaces the campaign panels
}

// BoardRollup summarizes portfolio health, cross-operator geomeans, and total GPU spend.
type BoardRollup struct {
	TotalCampaigns     int     `json:"total_campaigns"`
	ActiveCampaigns    int     `json:"active_campaigns"`
	ConfirmedCampaigns int     `json:"confirmed_campaigns"`
	FlipCampaigns      int     `json:"flip_campaigns"`
	StallCampaigns     int     `json:"stall_campaigns"`
	TotalSubmissions   int     `json:"total_submissions"`
	TotalGPUSeconds    float64 `json:"total_gpu_seconds"`
	InLoopGeomean      float64 `json:"in_loop_geomean_speedup"`
	ConfirmedGeomean   float64 `json:"confirmed_geomean_speedup"`
	AlertCount         int     `json:"alert_count"`
}

// BoardBudget tracks quota and time consumption against campaign_contracts limits.
type BoardBudget struct {
	HasContract     bool    `json:"has_contract"`
	UsedSubmissions int64   `json:"used_submissions"`
	MaxSubmissions  int64   `json:"max_submissions,omitempty"`
	FreePromotions  int64   `json:"free_promotions,omitempty"`
	FreeAblations   int64   `json:"free_ablations,omitempty"`
	T0Exempted      int64   `json:"t0_exempted,omitempty"`
	UsedGPUSeconds  float64 `json:"used_gpu_seconds"`
	MaxGPUSeconds   float64 `json:"max_gpu_seconds,omitempty"`
	UsedWallSeconds float64 `json:"used_wall_seconds"`
	MaxWallSeconds  float64 `json:"max_wall_seconds,omitempty"`
}

// BoardStep summarizes one submission row for sparklines, step tapes, and horizontal bar charts.
type BoardStep struct {
	Seq            int64   `json:"seq"`
	ID             string  `json:"id"`
	Purpose        string  `json:"purpose"`
	State          string  `json:"state"`
	Kind           string  `json:"kind"` // champ, gain, quick_ok, neutral, fail, t0, confirm_ok, confirm_fail, pending
	Glyph          string  `json:"glyph"`
	Speedup        float64 `json:"speedup,omitempty"`
	RatchetSpeedup float64 `json:"ratchet_speedup"`
	GPUSeconds     float64 `json:"gpu_seconds"`
	Tag            string  `json:"tag"`

	at         string  // finish time
	barSpeedup float64 // eased bar length while animating; 0 = draw Speedup
}

// BoardCaseBar represents one evaluated shape's speedup in the champion score measurement.
type BoardCaseBar struct {
	Case    int     `json:"case"`
	Speedup float64 `json:"speedup"`
}

// BoardKernelStats captures hardware resource footprint from the champion score submission.
type BoardKernelStats struct {
	GPUEventUs  float64 `json:"gpu_event_us,omitempty"`
	NumRegs     int     `json:"n_regs,omitempty"`
	NumSpills   int     `json:"n_spills,omitempty"`
	SharedBytes int     `json:"shared_bytes,omitempty"`
}

// CampaignBoard packs everything needed to render one campaign row and detail inspector.
type CampaignBoard struct {
	DBPath           string           `json:"db_path,omitempty"`
	DBName           string           `json:"db_name,omitempty"`
	CampaignID       string           `json:"campaign_id"`
	CampaignState    string           `json:"campaign_state"`
	Status           string           `json:"status"`
	ConfirmStatus    string           `json:"confirm_status"`
	ChampionID       string           `json:"champion_id,omitempty"`
	InLoopSpeedup    float64          `json:"in_loop_speedup"`
	ConfirmedSpeedup float64          `json:"confirmed_speedup"`
	DisplaySpeedup   float64          `json:"display_speedup"`
	OracleSpeedup    float64          `json:"oracle_speedup,omitempty"`
	HeadroomPct      float64          `json:"headroom_pct,omitempty"`
	TrailingBarren   int              `json:"trailing_barren"`
	GPUUtilPct       float64          `json:"gpu_util_pct"`
	SpanSeconds      float64          `json:"span_seconds"`
	Budget           BoardBudget      `json:"budget"`
	Kernel           BoardKernelStats `json:"kernel,omitempty"`
	Steps            []BoardStep      `json:"steps,omitempty"`
	Cases            []BoardCaseBar   `json:"cases,omitempty"`
	MinCaseSpeedup   float64          `json:"min_case_speedup,omitempty"`
	MaxCaseSpeedup   float64          `json:"max_case_speedup,omitempty"`
	RegressedCases   int              `json:"regressed_cases,omitempty"`
	OpenFrictions    int              `json:"open_frictions,omitempty"`
	Note             string           `json:"note,omitempty"`
	Alerts           []string         `json:"alerts,omitempty"`

	barScale float64 // eased step-bar maximum while animating; 0 = derive from Steps
}

type rawBoardExtra struct {
	Verdict           string  `json:"verdict"`
	Accepted          bool    `json:"accepted"`
	ErrorStage        string  `json:"error_stage"`
	GainVsBaselinePct float64 `json:"gain_vs_baseline_pct"`
	GeomeanSpeedup    float64 `json:"geomean_speedup"`
	ObjectiveSpeedup  float64 `json:"objective_speedup"`
	GPUEventUs        float64 `json:"gpu_event_us"`
	NumRegs           int     `json:"n_regs"`
	NumSpills         int     `json:"n_spills"`
	SharedBytes       int     `json:"shared_bytes"`
	AllCases          bool    `json:"all_cases"`
	CornerPassed      *bool   `json:"corner_checks_passed"`
	CornerError       string  `json:"corner_error"`
	Buckets           []struct {
		Bucket        string  `json:"bucket"`
		SpeedupVsRoot float64 `json:"speedup_vs_root"`
	} `json:"buckets"`
	LintResult struct {
		Errors []struct {
			RuleID string `json:"rule_id"`
		} `json:"errors"`
	} `json:"lint_result"`
	Cases []struct {
		Case        int     `json:"case"`
		BaselineUs  float64 `json:"baseline_us"`
		CandidateUs float64 `json:"candidate_us"`
		GPUEventUs  float64 `json:"gpu_event_us"`
	} `json:"cases"`
	Errors []string `json:"errors"`
}

// LoadBoardSuite reads one or more SQLite ledgers (or directories of ledgers) strictly read-only.
func LoadBoardSuite(ctx context.Context, dbInputs []string, campaignFilter string) (BoardSuite, error) {
	paths, err := DiscoverLedgerDBPaths(dbInputs)
	if err != nil {
		return BoardSuite{}, err
	}
	suite := BoardSuite{
		Schema:    "karsi-board/v1",
		Generated: nowUTC(),
	}
	filter := strings.TrimSpace(campaignFilter)
	var all []CampaignBoard
	for _, p := range paths {
		boards, err := loadBoardsFromDB(ctx, p)
		if err != nil {
			return suite, fmt.Errorf("read ledger %s: %w", p, err)
		}
		all = append(all, boards...)
	}
	suite.Campaigns = filterCampaignBoards(all, filter)
	suite.Rollup = computeBoardRollup(suite.Campaigns)
	return suite, nil
}

func filterCampaignBoards(all []CampaignBoard, filter string) []CampaignBoard {
	if filter == "" {
		return all
	}
	var exact, substr []CampaignBoard
	low := strings.ToLower(filter)
	for _, b := range all {
		if b.CampaignID == filter {
			exact = append(exact, b)
		} else if strings.Contains(strings.ToLower(b.CampaignID), low) || strings.Contains(strings.ToLower(b.DBName), low) {
			substr = append(substr, b)
		}
	}
	if len(exact) > 0 {
		return exact
	}
	return substr
}

func loadBoardsFromDB(ctx context.Context, dbPath string) ([]CampaignBoard, error) {
	db, err := store.OpenReadOnly(dbPath)
	if err != nil {
		return nil, err
	}
	defer db.Close()

	cids, err := db.ListCampaignIDs(ctx)
	if err != nil {
		return nil, err
	}
	frictions, err := db.ListFrictions(ctx, "")
	if err != nil {
		return nil, err
	}
	openFrictionByCamp := make(map[string][]store.Friction)
	for _, f := range frictions {
		if f.Status == "open" {
			openFrictionByCamp[f.CampaignID] = append(openFrictionByCamp[f.CampaignID], f)
		}
	}

	out := make([]CampaignBoard, 0, len(cids))
	for _, cid := range cids {
		subs, err := db.ListSubmissions(ctx, cid, "")
		if err != nil {
			return nil, err
		}
		state := "active"
		var camp store.Campaign
		if c, cerr := db.GetCampaign(ctx, cid); cerr == nil {
			camp = c
			if c.State != "" {
				state = c.State
			}
		}
		if len(subs) == 0 && state == "closed" {
			continue
		}
		audit, err := auditSingleCampaign(ctx, db, dbPath, cid, state, subs)
		if err != nil {
			return nil, err
		}
		budget := loadCampaignBudget(ctx, db, cid, state, camp, audit.Funnel)
		cb := buildCampaignBoard(dbPath, cid, state, subs, audit, budget, openFrictionByCamp[cid])
		out = append(out, cb)
	}
	return out, nil
}

func loadCampaignBudget(ctx context.Context, db *store.DB, cid, state string, camp store.Campaign, funnel FunnelEfficiencyStats) BoardBudget {
	b := BoardBudget{
		UsedGPUSeconds:  funnel.TotalGPUSeconds,
		UsedWallSeconds: funnel.CampaignSpanSeconds,
	}
	contract, err := db.GetCampaignContract(ctx, cid)
	if err != nil {
		b.UsedSubmissions = int64(funnel.ScoreCount + funnel.QuickCount)
		return b
	}
	b.HasContract = true
	if contract.MaxSubmissions != nil {
		b.MaxSubmissions = *contract.MaxSubmissions
	}
	if contract.MaxGPUMillis != nil {
		b.MaxGPUSeconds = roundAudit(float64(*contract.MaxGPUMillis) / 1000.0)
	}
	if contract.MaxWallMillis != nil {
		b.MaxWallSeconds = roundAudit(float64(*contract.MaxWallMillis) / 1000.0)
	}
	if usage, uerr := db.GetCampaignUsage(ctx, cid); uerr == nil {
		b.UsedSubmissions = usage.Submissions
		b.FreePromotions = usage.FreeScorePromotions
		b.FreeAblations = usage.FreeAblations
		b.T0Exempted = usage.T0Exempted
		b.UsedGPUSeconds = roundAudit(float64(usage.GPUMillis) / 1000.0)
		if state == "active" {
			b.UsedWallSeconds = roundAudit(float64(usage.WallMillis) / 1000.0)
		}
	}
	if state != "active" && b.UsedWallSeconds == 0 && camp.ClosedAt != nil {
		if st, okS := parseTS(contract.StartedAt); okS {
			if cl, okC := parseTS(*camp.ClosedAt); okC && cl.After(st) {
				b.UsedWallSeconds = roundAudit(cl.Sub(st).Seconds())
			}
		}
	}
	return b
}
