package search

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// single-knob coordinate perturbations around the current source before multi-knob combinations.
func expandSweepAssignments(baseSrc string, params map[string][]string, maxTrials int) []map[string]string {
	keys := orderedParamKeys(params)
	if len(keys) == 0 || maxTrials <= 0 {
		return nil
	}
	var out []map[string]string
	seen := map[string]bool{patch.CanonicalCodeHash(baseSrc): true}
	add := func(m map[string]string) {
		if len(out) >= maxTrials {
			return
		}
		rendered, err := renderTemplate(baseSrc, m)
		if err != nil {
			return
		}
		h := patch.CanonicalCodeHash(rendered)
		if seen[h] {
			return
		}
		seen[h] = true
		cp := make(map[string]string, len(m))
		for k, v := range m {
			cp[k] = v
		}
		out = append(out, cp)
	}

	// 1. Coordinate perturbations (one knob at a time) so high-leverage knobs are tested cleanly first.
	for _, k := range keys {
		for _, v := range params[k] {
			add(map[string]string{k: v})
			if len(out) >= maxTrials {
				return out
			}
		}
	}
	// 2. Full grid combinations up to maxTrials.
	for _, combo := range expandGrid(TuneSpace{Params: params, MaxTrials: maxTrials * 2}) {
		add(combo)
		if len(out) >= maxTrials {
			break
		}
	}
	return out
}

func hasCompleteLatencies(lats map[int]float64, cases []int) bool {
	if len(lats) == 0 || len(cases) == 0 {
		return false
	}
	for _, cid := range cases {
		u := lats[cid]
		if u <= 0 || math.IsNaN(u) || math.IsInf(u, 0) {
			return false
		}
	}
	return true
}

func copyCaseLatencies(lats map[int]float64, cases []int) map[int]float64 {
	out := make(map[int]float64, len(cases))
	for _, cid := range cases {
		out[cid] = lats[cid]
	}
	return out
}

// rescaleLatencies moves latencies that were timed next to the baseline from onto the baseline to. Two runs time
// the same baseline differently, so raw latencies of two runs show machine drift as a gain or a loss. A case
// without both baselines keeps its raw latency.
func rescaleLatencies(lats, from, to map[int]float64) map[int]float64 {
	if lats == nil {
		return nil
	}
	out := make(map[int]float64, len(lats))
	for cid, us := range lats {
		if f, t := from[cid], to[cid]; f > 0 && t > 0 {
			us *= t / f
		}
		out[cid] = us
	}
	return out
}

// submissionLatenciesOn returns the case latencies of a score result on the baseline base.
func submissionLatenciesOn(resultJSON string, cases []int, base map[int]float64) map[int]float64 {
	return rescaleLatencies(extractSubmissionCaseLatencies(resultJSON, cases), extractScoreBaselineUs(resultJSON, cases), base)
}

func extractSubmissionCaseLatencies(resultJSON string, cases []int) map[int]float64 {
	if strings.TrimSpace(resultJSON) == "" {
		return nil
	}
	var doc struct {
		CaseUs json.RawMessage `json:"case_us"`
		Cases  []struct {
			Case        int     `json:"case"`
			GPUEventUs  float64 `json:"gpu_event_us"`
			CandidateUs float64 `json:"candidate_us"`
		} `json:"cases"`
	}
	if json.Unmarshal([]byte(resultJSON), &doc) != nil || (len(doc.Cases) == 0 && len(doc.CaseUs) == 0) {
		return nil
	}
	m := make(map[int]float64, max(len(doc.Cases), len(cases)))
	if len(doc.CaseUs) > 0 {
		var cuMap map[int]float64
		if json.Unmarshal(doc.CaseUs, &cuMap) == nil {
			for cid, u := range cuMap {
				if u > 0 {
					m[cid] = u
				}
			}
		} else {
			var cuStr string
			if json.Unmarshal(doc.CaseUs, &cuStr) == nil {
				for tok := range strings.FieldsSeq(cuStr) {
					k, v, ok := strings.Cut(tok, ":")
					if !ok {
						continue
					}
					cid, err1 := strconv.Atoi(k)
					u, err2 := strconv.ParseFloat(strings.TrimSuffix(v, "us"), 64)
					if err1 == nil && err2 == nil && u > 0 {
						m[cid] = u
					}
				}
			}
		}
	}
	for _, row := range doc.Cases {
		u := row.GPUEventUs
		if u <= 0 {
			u = row.CandidateUs
		}
		if u > 0 {
			m[row.Case] = u
		}
	}
	if !hasCompleteLatencies(m, cases) {
		return nil
	}
	return copyCaseLatencies(m, cases)
}

func extractRootBaseFromSubmissions(subs []store.Submission, cases []int) map[int]float64 {
	for i := len(subs) - 1; i >= 0; i-- {
		sub := subs[i]
		if sub.Purpose != campaign.PurposeScore || sub.State != store.SubmissionDone || strings.TrimSpace(sub.ResultJSON) == "" {
			continue
		}
		var doc struct {
			Cases []struct {
				Case       int     `json:"case"`
				BaselineUs float64 `json:"baseline_us"`
			} `json:"cases"`
		}
		if json.Unmarshal([]byte(sub.ResultJSON), &doc) != nil || len(doc.Cases) < len(cases) {
			continue
		}
		m := make(map[int]float64, len(doc.Cases))
		for _, row := range doc.Cases {
			if row.BaselineUs > 0 {
				m[row.Case] = row.BaselineUs
			}
		}
		if hasCompleteLatencies(m, cases) {
			return copyCaseLatencies(m, cases)
		}
	}
	return nil
}

func isCorrectMixedScoreResult(resultJSON string, numCases int) bool {
	if strings.TrimSpace(resultJSON) == "" || numCases <= 0 {
		return false
	}
	var doc struct {
		Cases []struct {
			Case        int     `json:"case"`
			Verdict     string  `json:"verdict"`
			GPUEventUs  float64 `json:"gpu_event_us"`
			CandidateUs float64 `json:"candidate_us"`
		} `json:"cases"`
	}
	if json.Unmarshal([]byte(resultJSON), &doc) != nil || len(doc.Cases) < numCases {
		return false
	}
	hasGain := false
	for _, row := range doc.Cases {
		v := verify.CanonicalVerdict(row.Verdict, "")
		if v == "INCORRECT" || v == "CHECK_MEASUREMENT" {
			return false
		}
		if row.GPUEventUs <= 0 && row.CandidateUs <= 0 {
			return false
		}
		if v == "GAIN" {
			hasGain = true
		}
	}
	return hasGain
}

// specialistCompiledSig extracts a deterministic compiled device-code (.text/.hsaco/.cubin/.ptx)
// digest from cacheDir when present, or falls back to non-trivial adapter NativeSignatures.
func specialistCompiledSig(cacheDir string, runRes map[int]adapter.MeasureResult) string {
	if cacheDir != "" {
		if info, err := os.Stat(cacheDir); err == nil && info.IsDir() {
			var parts []string
			_ = filepath.WalkDir(cacheDir, func(p string, d fs.DirEntry, werr error) error {
				if werr != nil || d.IsDir() {
					return nil
				}
				name := strings.ToLower(d.Name())
				if strings.Contains(name, "utils") || strings.Contains(name, "launcher") {
					return nil
				}
				ext := filepath.Ext(name)
				switch ext {
				case ".hsaco", ".cubin", ".fatbin", ".ptx", ".amdgcn", ".so":
					if sig, serr := adapter.NativeArtifactSignature(p); serr == nil && sig != "" {
						parts = append(parts, ext+":"+sig)
					}
				}
				return nil
			})
			if len(parts) > 0 {
				sort.Strings(parts)
				sum := sha256.Sum256([]byte(strings.Join(parts, "|")))
				return "artifact:" + hex.EncodeToString(sum[:])
			}
		}
	}
	if len(runRes) > 0 {
		var cids []int
		for cid := range runRes {
			cids = append(cids, cid)
		}
		sort.Ints(cids)
		var sigs []string
		for _, cid := range cids {
			mr := runRes[cid]
			if mr.NativeSignature == nil || strings.TrimSpace(*mr.NativeSignature) == "" {
				continue
			}
			ns := strings.TrimSpace(*mr.NativeSignature)
			// Ignore mock signatures that simply echo the source SHA prefix.
			if len(mr.SourceSHA256) >= 8 && strings.Contains(ns, mr.SourceSHA256[:8]) {
				continue
			}
			sigs = append(sigs, fmt.Sprintf("%d:%s", cid, ns))
		}
		if len(sigs) == len(runRes) {
			sum := sha256.Sum256([]byte(strings.Join(sigs, "|")))
			return "run:" + hex.EncodeToString(sum[:])
		}
	}
	return ""
}

func matchesAblateSubmission(ctx context.Context, db *store.DB, campaignID, src string) bool {
	if db == nil || strings.TrimSpace(src) == "" {
		return false
	}
	sha := hashContent(src)
	subs, err := db.ListSubmissions(ctx, campaignID, "")
	if err != nil {
		return false
	}
	for _, sub := range subs {
		if sub.Purpose == campaign.PurposeAblate && sub.SourceSHA256 == sha {
			return true
		}
	}
	return false
}

func isAncestorInArchive(arch *Archive, ancestorID, nodeID string) bool {
	if arch == nil || ancestorID == "" || nodeID == "" {
		return false
	}
	if ancestorID == nodeID {
		return true
	}
	seen := make(map[string]bool, 8)
	cur := nodeID
	for cur != "" && !seen[cur] {
		seen[cur] = true
		cand, ok := arch.byID[cur]
		if !ok || cand == nil {
			break
		}
		if cand.ParentID == ancestorID {
			return true
		}
		cur = cand.ParentID
	}
	return false
}
