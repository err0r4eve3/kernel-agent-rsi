package search

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"sync"
	"unicode"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// ArchivePivotSuggestion recommends an older valid non-best ledger candidate when the
// current greedy lineage stalls (arXiv:2612.36303 §4.5 & App. D.5 diversity/5-gram overlap).
type ArchivePivotSuggestion struct {
	ParentID       string  `json:"parent_id"`
	SourcePath     string  `json:"source_path,omitempty"`
	Family         string  `json:"family,omitempty"`
	GainPct        float64 `json:"gain_vs_baseline_pct"`
	WinCases       []int   `json:"win_cases,omitempty"`
	CodeDissim     float64 `json:"code_dissimilarity,omitempty"`
	TrailingBarren int     `json:"trailing_barren"`
	Why            string  `json:"why,omitempty"`
}

func activeHintPolicyForRoot(root string) harness.HintPolicy {
	if strings.TrimSpace(root) == "" {
		return harness.DefaultHintPolicy()
	}
	_, pol := harness.LoadLiveSurface(harness.LiveHarnessDir(root))
	return pol
}

// computeTrailingBarren counts terminal non-ablate, non-confirm, non-infra submissions
// since the last ratchet-improving accepted GAIN (including the first GAIN even when
// gain_vs_baseline_pct is omitted or <= 0).
func computeTrailingBarren(subs []store.Submission) int {
	haveBest := false
	bestGain := -math.MaxFloat64
	barren := 0
	for _, s := range subs {
		if !countsAsTurn(s) {
			continue
		}
		if s.Purpose == campaign.PurposeScore {
			var r struct {
				Accepted          bool    `json:"accepted"`
				GainVsBaselinePct float64 `json:"gain_vs_baseline_pct"`
			}
			_ = json.Unmarshal([]byte(s.ResultJSON), &r)
			if resultVerdict(s) == "GAIN" || r.Accepted {
				if !haveBest || r.GainVsBaselinePct > bestGain {
					bestGain = r.GainVsBaselinePct
					haveBest = true
					barren = 0
					continue
				}
			}
		}
		barren++
	}
	return barren
}

// countsAsTurn is false for a submission that says nothing about the search: not judged, a re-test, or an ablation.
func countsAsTurn(s store.Submission) bool {
	return s.Terminal() && s.State != store.SubmissionInfra && s.State != store.SubmissionVoid &&
		s.Purpose != store.PurposeConfirm && s.Purpose != campaign.PurposeAblate
}

// token5GramDissimilarity computes 1 - Jaccard(5-grams(a), 5-grams(b)) on stripped code tokens.
func token5GramDissimilarity(srcA, srcB string) float64 {
	toksA := tokenizeCode(patch.StripSourceComments(srcA))
	toksB := tokenizeCode(patch.StripSourceComments(srcB))
	if len(toksA) == 0 && len(toksB) == 0 {
		return 0
	}
	if len(toksA) < 5 || len(toksB) < 5 {
		return setJaccardDissim(toStringSet(toksA), toStringSet(toksB))
	}
	gA := make(map[string]bool, len(toksA)-4)
	for i := 0; i <= len(toksA)-5; i++ {
		gA[strings.Join(toksA[i:i+5], "\x00")] = true
	}
	gB := make(map[string]bool, len(toksB)-4)
	for i := 0; i <= len(toksB)-5; i++ {
		gB[strings.Join(toksB[i:i+5], "\x00")] = true
	}
	return setJaccardDissim(gA, gB)
}

func toStringSet(items []string) map[string]bool {
	s := make(map[string]bool, len(items))
	for _, x := range items {
		s[x] = true
	}
	return s
}

func setJaccardDissim(sA, sB map[string]bool) float64 {
	inter := 0
	for k := range sA {
		if sB[k] {
			inter++
		}
	}
	union := len(sA) + len(sB) - inter
	if union <= 0 {
		return 0
	}
	return math.Round((1.0-float64(inter)/float64(union))*1000) / 1000
}

func tokenizeCode(src string) []string {
	var toks []string
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			toks = append(toks, cur.String())
			cur.Reset()
		}
	}
	for _, r := range src {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' {
			cur.WriteRune(r)
		} else if unicode.IsSpace(r) {
			flush()
		} else {
			flush()
			toks = append(toks, string(r))
		}
	}
	flush()
	return toks
}

func isTunerMetaFamily(f string) bool {
	switch strings.ToLower(strings.TrimSpace(f)) {
	case "knob_sweep", "autotune", "bucket_router_synthesis", "probe":
		return true
	default:
		return false
	}
}

func readSourceForPivot(c *Candidate) string {
	if c == nil || c.SourcePath == "" {
		return ""
	}
	b, err := os.ReadFile(c.SourcePath)
	if err != nil {
		return ""
	}
	return string(b)
}

// dissimByHashes keeps the code distance of two sources by their content hashes. The best candidate is compared
// with the whole archive on every reply, and the distance of two snapshots never changes.
var dissimByHashes sync.Map // [2]string -> float64

func candidateDissimilarity(a, b *Candidate) float64 {
	key := [2]string{a.SourceHash, b.SourceHash}
	known := a.SourceHash != "" && b.SourceHash != ""
	if known {
		if d, ok := dissimByHashes.Load(key); ok {
			return d.(float64)
		}
	}
	srcA, srcB := readSourceForPivot(a), readSourceForPivot(b)
	if srcA == "" || srcB == "" {
		return 0
	}
	d := token5GramDissimilarity(srcA, srcB)
	if known {
		dissimByHashes.Store(key, d)
	}
	return d
}

// selectHeterogeneousArchivePivot returns a valid older archive candidate (or root) to branch from
// when trailingBarren >= minTurns. Candidates are scored by per-shape wins against best, family
// novelty, and 5-gram code dissimilarity.
func selectHeterogeneousArchivePivot(arch *Archive, cases []int, trailingBarren, minTurns int) *ArchivePivotSuggestion {
	if arch == nil || minTurns <= 0 || trailingBarren < minTurns {
		return nil
	}
	best := arch.Best()
	if best == nil {
		return nil
	}
	var bestSug *ArchivePivotSuggestion
	bestScore := -1.0
	for _, cand := range arch.All {
		if cand == nil || cand.ID == "" || cand.ID == best.ID {
			continue
		}
		if cand.ID != "root" && (!cand.Valid || cand.StaleSource != "") {
			continue
		}
		var winCases []int
		if len(best.CaseLatenciesUs) > 0 && len(cand.CaseLatenciesUs) > 0 {
			for _, cid := range cases {
				bu, cu := best.CaseLatenciesUs[cid], cand.CaseLatenciesUs[cid]
				if bu > 0 && cu > 0 && cu < bu*0.98 {
					winCases = append(winCases, cid)
				}
			}
			slices.Sort(winCases)
		}
		famDiff := best.Family != "" && cand.Family != "" && !strings.EqualFold(cand.Family, best.Family)
		dissim := candidateDissimilarity(best, cand)
		if len(winCases) == 0 && isTunerMetaFamily(best.Family) && best.ParentID == cand.ID && cand.ID != "root" {
			continue
		}
		if len(winCases) == 0 && dissim < 0.25 && (isTunerMetaFamily(best.Family) || isTunerMetaFamily(cand.Family) || best.ParentID == cand.ID) {
			famDiff = false
		}
		if len(winCases) == 0 && !famDiff && dissim < 0.25 && cand.ID != "root" {
			continue
		}
		score := float64(len(winCases))*2.0 + dissim
		if famDiff {
			score += 1.0
		}
		if cand.ID == "root" && len(winCases) == 0 {
			score = 0.05
		}
		if score > bestScore {
			bestScore = score
			var reasons []string
			if len(winCases) > 0 {
				reasons = append(reasons, fmt.Sprintf("beats current best on cases %v", winCases))
			}
			if famDiff {
				reasons = append(reasons, fmt.Sprintf("distinct family %q vs %q", cand.Family, best.Family))
			}
			if dissim >= 0.2 {
				reasons = append(reasons, fmt.Sprintf("token-5gram dissimilarity=%.2f", dissim))
			}
			if len(reasons) == 0 {
				reasons = append(reasons, "restart from clean baseline after stagnation")
			}
			bestSug = &ArchivePivotSuggestion{
				ParentID:       cand.ID,
				SourcePath:     cand.SourcePath,
				Family:         cand.Family,
				GainPct:        round3(cand.SpeedupPct),
				WinCases:       winCases,
				CodeDissim:     dissim,
				TrailingBarren: trailingBarren,
				Why:            strings.Join(reasons, "; "),
			}
		}
	}
	return bestSug
}

// buildOnlineResidualDiagnosis delegates to datarsi.SynthesizeResidualDiagnosis when a campaign
// remains at zero promoted GAINs after trailingBarren >= minTurns unmasked failures.
func buildOnlineResidualDiagnosis(subs []store.Submission, hasChampion bool, trailingBarren, minTurns int) *datarsi.TeacherDiagnosis {
	if hasChampion || minTurns <= 0 || trailingBarren < minTurns {
		return nil
	}
	var trajs []datarsi.Trajectory
	// Walk newest-first so SynthesizeResidualDiagnosis picks the latest unmasked failure.
	for i := len(subs) - 1; i >= 0; i-- {
		s := subs[i]
		if !s.Terminal() || s.Purpose == store.PurposeConfirm || s.Purpose == campaign.PurposeAblate {
			continue
		}
		verdict, errStage, diag := parseSubmissionDiag(s)
		if len(trajs) == 0 && (verdict == "GAIN" || verdict == "PASS_FASTER") {
			return nil // the latest draft is faster: it needs a score, not a diagnosis
		}
		if s.State == store.SubmissionInfra || s.State == store.SubmissionVoid {
			verdict = "INFRA_ERROR"
		}
		masked, reason := datarsi.ClassifyMaskSample(verdict, diag, s.Reason, "", false, false)
		trajs = append(trajs, datarsi.Trajectory{
			EpisodeID:    s.ID,
			Verdict:      verdict,
			FailClass:    errStage,
			TraceExcerpt: diag,
			Summary:      s.Reason,
			MaskSample:   masked,
			MaskReason:   reason,
		})
	}
	if len(trajs) == 0 {
		return nil
	}
	vc, err := sharedAutonomyVerifier()
	if err != nil {
		return nil // the diagnosis quotes a trace, so there is none without redaction
	}
	diag, err := datarsi.SynthesizeResidualDiagnosis(trajs, vc)
	if err != nil {
		return nil
	}
	return &diag
}
