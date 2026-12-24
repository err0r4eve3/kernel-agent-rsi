package relay

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// summaryView is the subset of optimize-summary.json the relay reads.
type summaryView struct {
	IterationsRun int             `json:"iterations_run"`
	Best          *candidateView  `json:"best"`
	Candidates    []candidateView `json:"candidates"`
}

type candidateView struct {
	ID              string             `json:"id"`
	Family          string             `json:"family"`
	Verdict         string             `json:"verdict"`
	SpeedupPct      float64            `json:"speedup_pct"`
	Valid           bool               `json:"valid"`
	Confirmed       *bool              `json:"confirmed"`
	CaseLatenciesUs map[string]float64 `json:"case_latencies_us"`
	CaseVerdicts    map[string]string  `json:"case_verdicts"`
}

// configView is the subset of an optimize config the digest describes.
type configView struct {
	Cases         []int            `json:"cases"`
	CaseWorkloads []map[string]any `json:"case_workloads"`
	ArchSpec      map[string]any   `json:"arch_spec"`
}

func readJSON(path string, v any) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(raw, v)
}

func loadSummaryFromCampaignDB(dbPath, campaignID string) (summaryView, error) {
	var s summaryView
	db, err := store.OpenReadOnly(dbPath)
	if err != nil {
		return s, fmt.Errorf("open campaign db %q: %w", dbPath, err)
	}
	defer db.Close()
	ctx := context.Background()
	ids := []string{campaignID}
	if strings.TrimSpace(campaignID) == "" {
		ids, err = db.ListCampaignIDs(ctx)
		if err != nil || len(ids) == 0 {
			return s, err
		}
	}
	for _, cid := range ids {
		subs, err := db.ListSubmissions(ctx, cid, store.SubmissionDone)
		if err != nil {
			return s, err
		}
		confirmMap := make(map[string]bool)
		confirmGain := make(map[string]float64)
		for _, sub := range subs {
			if sub.Purpose != store.PurposeConfirm || sub.ResultJSON == "" {
				continue
			}
			var conf struct {
				Champion   string  `json:"champion"`
				PrunedFrom string  `json:"pruned_from"`
				GainPct    float64 `json:"gain_vs_baseline_pct"`
				Retested   []struct {
					ID         string  `json:"id"`
					PrunedFrom string  `json:"pruned_from"`
					Confirmed  bool    `json:"confirmed"`
					GainPct    float64 `json:"gain_vs_baseline_pct"`
				} `json:"retested"`
			}
			if json.Unmarshal([]byte(sub.ResultJSON), &conf) == nil {
				for _, rt := range conf.Retested {
					confirmMap[rt.ID] = rt.Confirmed
					confirmGain[rt.ID] = rt.GainPct
					if rt.PrunedFrom != "" && rt.Confirmed {
						confirmMap[rt.PrunedFrom] = true
						confirmGain[rt.PrunedFrom] = rt.GainPct
					}
				}
				if conf.Champion != "" {
					confirmMap[conf.Champion] = true
					confirmGain[conf.Champion] = conf.GainPct
					if conf.PrunedFrom != "" {
						confirmMap[conf.PrunedFrom] = true
						confirmGain[conf.PrunedFrom] = conf.GainPct
					}
				}
			}
		}
		for _, sub := range subs {
			if sub.Purpose != "score" {
				continue
			}
			s.IterationsRun++
			var res struct {
				Verdict  string  `json:"verdict"`
				Accepted bool    `json:"accepted"`
				GainPct  float64 `json:"gain_vs_baseline_pct"`
				Cases    []struct {
					Case        int     `json:"case"`
					Verdict     string  `json:"verdict"`
					CandidateUs float64 `json:"candidate_us"`
				} `json:"cases"`
			}
			_ = json.Unmarshal([]byte(sub.ResultJSON), &res)
			lats := make(map[string]float64, len(res.Cases))
			verds := make(map[string]string, len(res.Cases))
			for _, co := range res.Cases {
				k := strconv.Itoa(co.Case)
				if co.CandidateUs > 0 {
					lats[k] = co.CandidateUs
				}
				if co.Verdict != "" {
					verds[k] = co.Verdict
				}
			}
			valid := res.Accepted || res.Verdict == "GAIN" || res.Verdict == "REGRESSION" || res.Verdict == "REGRESSION_VS_PARENT" || res.Verdict == "NEUTRAL"
			var confPtr *bool
			gain := res.GainPct
			if cv, ok := confirmMap[sub.ID]; ok {
				cvCopy := cv
				confPtr = &cvCopy
				if cv {
					gain = confirmGain[sub.ID]
				}
			}
			candID := sub.ID
			if len(ids) > 1 {
				candID = cid + ":" + sub.ID
			}
			cv := candidateView{
				ID:              candID,
				Family:          sub.Family,
				Verdict:         res.Verdict,
				SpeedupPct:      gain,
				Valid:           valid,
				Confirmed:       confPtr,
				CaseLatenciesUs: lats,
				CaseVerdicts:    verds,
			}
			s.Candidates = append(s.Candidates, cv)
			if valid && (confPtr == nil || *confPtr) {
				if s.Best == nil || cv.SpeedupPct > s.Best.SpeedupPct {
					bestCopy := cv
					s.Best = &bestCopy
				}
			}
		}
	}
	return s, nil
}

// LoadSummary reads optimize-summary.json, or an active CampaignService ledger (campaigns.db,
// a campaign root/directory, or <campaign>/report.json); a missing file yields an empty summary.
func LoadSummary(path string) (summaryView, error) {
	var s summaryView
	if path == "" {
		return s, nil
	}
	info, err := os.Stat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return s, nil
		}
		return s, fmt.Errorf("read summary: %w", err)
	}
	if info.IsDir() {
		if _, err := os.Stat(filepath.Join(path, "campaigns.db")); err == nil {
			return loadSummaryFromCampaignDB(filepath.Join(path, "campaigns.db"), "")
		}
		parentDB := filepath.Join(filepath.Dir(path), "campaigns.db")
		if _, err := os.Stat(parentDB); err == nil {
			return loadSummaryFromCampaignDB(parentDB, filepath.Base(path))
		}
		path = filepath.Join(path, "report.json")
	} else if strings.HasSuffix(strings.ToLower(path), ".db") || strings.HasSuffix(strings.ToLower(path), ".sqlite") {
		return loadSummaryFromCampaignDB(path, "")
	} else if filepath.Base(path) == "report.json" {
		parentDB := filepath.Join(filepath.Dir(filepath.Dir(path)), "campaigns.db")
		if _, err := os.Stat(parentDB); err == nil {
			return loadSummaryFromCampaignDB(parentDB, filepath.Base(filepath.Dir(path)))
		}
	}
	if err := readJSON(path, &s); err != nil && !os.IsNotExist(err) {
		return s, fmt.Errorf("read summary: %w", err)
	}
	return s, nil
}

// Sync folds evaluated candidates into their cards and closes cards whose budget is spent.
// A card without evaluated candidates in the summary keeps its status. It returns the number
// of cards whose result changed.
func (q Queue) Sync(summaryPath string) (int, error) {
	// LoadSummary tolerates a missing file for the digest; syncing needs real results.
	if summaryPath == "" {
		return 0, errors.New("sync: no optimize summary configured (pass --summary)")
	}
	if _, err := os.Stat(summaryPath); err != nil {
		return 0, fmt.Errorf("sync: optimize summary: %w", err)
	}
	s, err := LoadSummary(summaryPath)
	if err != nil {
		return 0, err
	}
	agg := map[string]*CardResult{}
	for _, c := range s.Candidates {
		id := CardIDFromFamily(c.Family)
		if id == "" {
			continue
		}
		r := agg[id]
		if r == nil {
			r = &CardResult{Verdicts: map[string]int{}}
			agg[id] = r
		}
		r.Candidates++
		r.Verdicts[c.Verdict]++
		if c.Valid {
			r.Valid++
			if r.BestCandidate == "" || c.SpeedupPct > r.BestGainPct {
				r.BestGainPct = c.SpeedupPct
				r.BestCandidate = c.ID
				r.Confirmed = c.Confirmed
			}
		}
	}
	changed := 0
	err = q.Update(func(all *[]Card, _ *int) error {
		for i := range *all {
			c := &(*all)[i]
			r := agg[c.ID]
			if r == nil {
				continue
			}
			c.Result = r
			changed++
			if c.Status == StatusTried || c.Status == StatusActive {
				if r.Valid > 0 && r.BestGainPct > 0 && (r.Confirmed == nil || *r.Confirmed) {
					c.Status = StatusGain
				} else if c.Status == StatusTried {
					c.Status = StatusNoGain
				}
			}
		}
		return nil
	})
	return changed, err
}

// DigestInput collects everything the outbound digest may describe.
type DigestInput struct {
	Goal                   string   // free text from the human: target, hardware class, constraints
	HardwareProfileSummary string   // optional hardware fingerprint / empirical metrics summary
	ConfigPath             string   // optimize config (cases, workloads)
	SummaryPath            string   // optimize-summary.json
	Queue                  Queue    // hypothesis cards and their results
	RedactTerms            []string // extra words to mask (project code names, chip SKUs, ...)
	MaxBytes               int      // hard cap, default 6000
	IncludeShape           bool     // include workload dimensions (off: only case IDs and timings)
}

// BuildDigest renders the redacted, size-capped consultation package for the external model.
func BuildDigest(in DigestInput) (string, error) {
	if in.MaxBytes <= 0 {
		in.MaxBytes = 6000
	}
	var cfg configView
	if in.ConfigPath != "" {
		if err := readJSON(in.ConfigPath, &cfg); err != nil {
			return "", fmt.Errorf("read config: %w", err)
		}
	}
	sum, err := LoadSummary(in.SummaryPath)
	if err != nil {
		return "", err
	}
	cards, err := in.Queue.Load()
	if err != nil {
		return "", err
	}

	var head, body strings.Builder
	head.WriteString("# Kernel optimization consult (karsi-relay/v1)\n\n")
	if strings.TrimSpace(in.Goal) != "" {
		fmt.Fprintf(&head, "## Goal\n%s\n\n", strings.TrimSpace(in.Goal))
	}
	if strings.TrimSpace(in.HardwareProfileSummary) != "" {
		fmt.Fprintf(&head, "## Hardware Profile\n%s\n\n", strings.TrimSpace(in.HardwareProfileSummary))
	}

	if len(cfg.Cases) > 0 || len(cfg.CaseWorkloads) > 0 {
		body.WriteString("## Cases\n| case | workload | baseline us | best us |\n|---|---|---|---|\n")
		best := map[string]float64{}
		if sum.Best != nil {
			best = sum.Best.CaseLatenciesUs
		}
		n := len(cfg.Cases)
		if len(cfg.CaseWorkloads) > n {
			n = len(cfg.CaseWorkloads)
		}
		for i := 0; i < n; i++ {
			id := fmt.Sprint(i + 1)
			if i < len(cfg.Cases) {
				id = fmt.Sprint(cfg.Cases[i])
			}
			wl, base := "-", "-"
			if i < len(cfg.CaseWorkloads) {
				w := cfg.CaseWorkloads[i]
				if v, ok := w["measured_us"]; ok {
					base = fmt.Sprint(v)
				}
				if in.IncludeShape {
					wl = workloadText(w)
				} else if v, ok := w["op_type"]; ok {
					wl = fmt.Sprint(v)
				}
			}
			b := "-"
			if v, ok := best[id]; ok {
				b = fmt.Sprintf("%.2f", v)
			}
			fmt.Fprintf(&body, "| %s | %s | %s | %s |\n", id, wl, base, b)
		}
		body.WriteString("\n")
	}

	if sum.IterationsRun > 0 || len(sum.Candidates) > 0 {
		fmt.Fprintf(&body, "## Search so far\niterations: %d, candidates: %d\n", sum.IterationsRun, len(sum.Candidates))
		if sum.Best != nil {
			fmt.Fprintf(&body, "best: family=%s gain=%.2f%% verdict=%s%s\n", sum.Best.Family, sum.Best.SpeedupPct, sum.Best.Verdict, confirmText(sum.Best.Confirmed))
		}
		fams := map[string][2]int{} // family -> {tried, valid-with-gain}
		for _, c := range sum.Candidates {
			f := fams[c.Family]
			f[0]++
			if c.Valid && c.SpeedupPct > 0 {
				f[1]++
			}
			fams[c.Family] = f
		}
		keys := make([]string, 0, len(fams))
		for k := range fams {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&body, "- family %s: %d tried, %d with gain\n", firstNonEmpty(k, "(none)"), fams[k][0], fams[k][1])
		}
		body.WriteString("\n")
	}

	if len(cards) > 0 {
		body.WriteString("## Hypotheses already queued or tested\n")
		for _, c := range cards {
			fmt.Fprintf(&body, "- %s [%s] %s", c.ID, c.Status, c.Title)
			if c.Result != nil {
				fmt.Fprintf(&body, " — %d candidates, %d correct, best %.2f%%%s", c.Result.Candidates, c.Result.Valid, c.Result.BestGainPct, confirmText(c.Result.Confirmed))
			}
			body.WriteString("\n")
		}
		body.WriteString("\n")
	}

	tail := replyFormat

	text := head.String() + body.String()
	text = Redact(text, in.RedactTerms)
	if budget := in.MaxBytes - len(tail); len(text) > budget {
		if budget < 200 {
			budget = 200
		}
		text = truncateUTF8(text, budget) + "\n…(truncated)\n\n"
	}
	return text + tail, nil
}

const replyFormat = `## Request
Propose 3-5 independent, testable optimization hypotheses for the kernel above, best expected value first.
A weak model will implement each one as small SEARCH/REPLACE edits, so each hypothesis must be concrete:
name the code change, not a direction. Skip anything listed above as no_gain unless you explain what is different.
Reply with ONE JSON block only:
` + "```json" + `
{"hypotheses": [
  {"title": "...", "family": "split_kv|vectorize|pipeline|tiling|layout|fusion|occupancy|other",
   "target_cases": [1, 2], "rationale": "why this helps here, citing the numbers above",
   "steps": ["concrete edit 1", "concrete edit 2"], "params": {"NUM_SPLITS": "8"},
   "expected_gain_pct": 10, "kill_if": "when to stop trying", "max_attempts": 4}
]}
` + "```\n"

func confirmText(b *bool) string {
	if b == nil {
		return ""
	}
	if *b {
		return " (confirmed by re-test)"
	}
	return " (NOT confirmed by re-test)"
}

func workloadText(w map[string]any) string {
	keys := make([]string, 0, len(w))
	for k := range w {
		if k == "measured_us" {
			continue
		}
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, fmt.Sprintf("%s=%v", k, w[k]))
	}
	return strings.Join(parts, " ")
}

func truncateUTF8(s string, n int) string {
	if len(s) <= n {
		return s
	}
	for n > 0 && (s[n]&0xC0) == 0x80 {
		n--
	}
	return s[:n]
}

var redactRules = []struct {
	re   *regexp.Regexp
	with string
}{
	{regexp.MustCompile(`(?i)\bbearer[ \t]+\S+`), "bearer <redacted>"},
	{regexp.MustCompile(`(?i)\b(authorization)["']?[ \t]*[:=][^\n]*`), "$1=<redacted>"},
	{regexp.MustCompile(`(?i)([\w-]*(?:api[_-]?key|token|secret|password|passwd))["']?[ \t]*[:=][ \t]*(?:"[^"\n]*"|'[^'\n]*'|\S+)`), "$1=<redacted>"},
	{regexp.MustCompile(`(?i)(--?[\w-]*(?:api[_-]?key|token|secret|password|passwd))[ \t]+\S+`), "$1 <redacted>"},
	{regexp.MustCompile(`\b(sk|ghp|gho|xox[abp]|AKIA)[-_A-Za-z0-9]{10,}`), "<secret>"},
	{regexp.MustCompile(`[A-Za-z][A-Za-z0-9+.-]*://[^\s)>\]"']+`), "<url>"},
	{regexp.MustCompile(`[\w.+-]+@[\w-]+(\.[\w-]+)+|[\w.+-]{2,}@[\w-]{2,}`), "<email>"},
	{regexp.MustCompile(`\b\d{1,3}(\.\d{1,3}){3}(:\d+)?\b`), "<ip>"},
	{regexp.MustCompile(`(?i)\b[a-z0-9-]+(\.[a-z0-9-]+)*\.(internal|local|lan|corp|intra|intranet|cluster)\b`), "<host>"},
	{regexp.MustCompile(`(?i)\b(ssh|mosh|sftp|telnet|ping)((?:[ \t]+-\w+(?:[ \t]+\d+)?)*)[ \t]+[a-z0-9][\w.-]*`), "$1$2 <host>"},
	{regexp.MustCompile(`\b[A-Za-z0-9][\w.-]*:(~?/[\w.])`), "<host>:$1"},
	// The last part of a path stays only when it is a file name. A directory can be a user or a project.
	{regexp.MustCompile(`(?:\b[A-Za-z]:|\\)\\+(?:[^\\\s"']+\\+)+([^\\\s"']+\.[A-Za-z]\w*)`), "<path>/$1"},
	{regexp.MustCompile(`(?:\b[A-Za-z]:|\\)\\+[^\s"']+`), "<path>"},
	{regexp.MustCompile(`(?:~|/)(?:[\w.@+-]+/)+([\w.@+-]+\.[A-Za-z]\w*)`), "<path>/$1"},
	{regexp.MustCompile(`(?:~|/)(?:[\w.@+-]+/)+[\w.@+-]*`), "<path>"},
	{regexp.MustCompile(`(^|[\s"'` + "`" + `=(,:\[])~?/[\w.@+-]+`), "$1<path>"},
	{regexp.MustCompile(`\b[0-9a-fA-F]{32,}\b`), "<hash>"},
}

var blobRe = regexp.MustCompile(`[A-Za-z0-9+/_=-]{32,}`)

// looksLikeBlob is true for long tokens with several digits and letters of both cases (keys, base64),
// and false for long identifiers such as family tags.
func looksLikeBlob(s string) bool {
	var d, u, l int
	for _, r := range s {
		switch {
		case r >= '0' && r <= '9':
			d++
		case r >= 'A' && r <= 'Z':
			u++
		case r >= 'a' && r <= 'z':
			l++
		}
	}
	return d >= 3 && u >= 3 && l >= 3
}

// Redact masks secrets, URLs, emails, IPs, intranet hostnames, absolute paths, long hashes and
// caller-listed terms. The digest leaves the intranet, so it fails toward over-masking.
func Redact(s string, terms []string) string {
	for _, r := range redactRules {
		s = r.re.ReplaceAllString(s, r.with)
	}
	s = blobRe.ReplaceAllStringFunc(s, func(m string) string {
		if looksLikeBlob(m) {
			return "<blob>"
		}
		return m
	})
	for _, t := range terms {
		t = strings.TrimSpace(t)
		if t == "" {
			continue
		}
		s = regexp.MustCompile(`(?i)`+regexp.QuoteMeta(t)).ReplaceAllString(s, "<masked>")
	}
	return s
}

// ExportAKA renders a card as a Direction brief that an AKA (Atrex Kernel Agent) operator can
// paste into the coding agent's session; AKA's own Reviewer then admits or rejects it.
func ExportAKA(c Card) string {
	var b strings.Builder
	fmt.Fprintf(&b, "Propose and start an optimization Direction for this externally advised hypothesis (%s).\n\n", c.ID)
	fmt.Fprintf(&b, "Objective: %s\n", c.Title)
	if len(c.TargetCases) > 0 {
		fmt.Fprintf(&b, "Applicability: workloads/cases %s\n", joinInts(c.TargetCases))
	}
	if c.Rationale != "" {
		fmt.Fprintf(&b, "Rationale: %s\n", c.Rationale)
	}
	if len(c.Steps) > 0 {
		b.WriteString("Planned candidates:\n")
		for i, s := range c.Steps {
			fmt.Fprintf(&b, "  %d. %s\n", i+1, s)
		}
	}
	if len(c.Params) > 0 {
		fmt.Fprintf(&b, "Parameters to try: %s\n", joinParams(c.Params))
	}
	if c.ExpectedGainPct != 0 {
		fmt.Fprintf(&b, "Expected gain: about %.0f%% (advisor estimate, unverified)\n", c.ExpectedGainPct)
	}
	fmt.Fprintf(&b, "Stop when: %s\n", firstNonEmpty(c.KillIf, fmt.Sprintf("%d candidates show no correct gain", c.maxAttempts())))
	b.WriteString("Keep evaluation, tolerances and timing untouched; submit every candidate through the normal Evaluate path.\n")
	return b.String()
}
