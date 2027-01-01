package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
)

const (
	defectLedgerPath   = "docs/defect-classes.json"
	defectBaselinePath = "docs/defect-baseline.txt"
)

// defectLedger records what code review found, by class. The question that it answers is whether reviews keep
// finding classes that are already known.
type defectLedger struct {
	Schema  string         `json:"schema"`
	Reviews []defectReview `json:"reviews"`
	Classes []defectClass  `json:"classes"`
}

type defectReview struct {
	ID       string `json:"id"`
	Date     string `json:"date"`
	Commit   string `json:"commit"`          // the code that was reviewed
	Dirty    string `json:"dirty,omitempty"` // uncommitted changes that were reviewed too
	Findings int    `json:"findings"`
	// Complete says that every finding is in the ledger or in OneOffs, so the repeat share is exact.
	Complete bool     `json:"complete"`
	OneOffs  []string `json:"one_offs,omitempty"`
}

type defectClass struct {
	ID          string             `json:"id"`
	Property    string             `json:"property"` // what must hold for every member of the class
	Layer       string             `json:"layer"`    // structure, check, property-test, manual
	Enforcers   []string           `json:"enforcers,omitempty"`
	Since       string             `json:"since,omitempty"` // date from which the enforcer runs
	WhyManual   string             `json:"why_manual,omitempty"`
	Occurrences []defectOccurrence `json:"occurrences"`
}

type defectOccurrence struct {
	Review   string `json:"review"`
	Finding  string `json:"finding"` // number in the review
	What     string `json:"what"`
	MissedBy string `json:"missed_by"` // why the checks of that day let it through
	Status   string `json:"status"`    // open, fixed
}

var defectDateRe = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}$`)

// validateLedger returns one message for each problem.
func validateLedger(root string, l *defectLedger) []string {
	var bad []string
	addf := func(format string, a ...any) { bad = append(bad, fmt.Sprintf(format, a...)) }
	if l.Schema != "karsi-defect-classes/v1" {
		addf("schema is %q, want karsi-defect-classes/v1", l.Schema)
	}
	if len(l.Classes) == 0 || len(l.Reviews) == 0 {
		addf("the ledger has no classes or no reviews")
	}
	reviews, filed := map[string]defectReview{}, map[string]map[string]bool{}
	for _, r := range l.Reviews {
		if r.ID == "" || !defectDateRe.MatchString(r.Date) || r.Commit == "" || r.Findings <= 0 {
			addf("review %q needs id, date, commit, and findings", r.ID)
		}
		if _, dup := reviews[r.ID]; dup {
			addf("review %q is listed twice", r.ID)
		}
		reviews[r.ID] = r
		filed[r.ID] = map[string]bool{}
		for _, f := range r.OneOffs {
			if !findingInRange(f, r) {
				addf("review %s: one-off %q is not a finding number from 1 to %d", r.ID, f, r.Findings)
			}
			filed[r.ID][f] = true
		}
	}
	seen := map[string]bool{}
	for _, c := range l.Classes {
		if c.ID == "" || seen[c.ID] {
			addf("class id %q is empty or repeated", c.ID)
		}
		seen[c.ID] = true
		if strings.TrimSpace(c.Property) == "" {
			addf("class %s: property is empty; state what must hold for every member", c.ID)
		}
		dates := map[string]bool{}
		for _, o := range c.Occurrences {
			r, ok := reviews[o.Review]
			if !ok {
				addf("class %s: review %q is not in reviews", c.ID, o.Review)
				continue
			}
			dates[r.Date] = true
			filed[o.Review][o.Finding] = true
			if !findingInRange(o.Finding, r) {
				addf("class %s: %q is not a finding number from 1 to %d of %s", c.ID, o.Finding, r.Findings, r.ID)
			}
			if strings.TrimSpace(o.What) == "" {
				addf("class %s: %s #%s needs what", c.ID, o.Review, o.Finding)
			}
			if strings.TrimSpace(o.MissedBy) == "" {
				addf("class %s: %s #%s has no missed_by; say why the checks of that day let it through", c.ID, o.Review, o.Finding)
			}
			if o.Status != "open" && o.Status != "fixed" {
				addf("class %s: %s #%s has status %q, want open or fixed", c.ID, o.Review, o.Finding, o.Status)
			}
			if r.Complete && o.Status != "fixed" {
				addf("class %s: %s #%s is %q in a complete review, want fixed", c.ID, o.Review, o.Finding, o.Status)
			}
			if c.Layer != "manual" && defectDateRe.MatchString(c.Since) && c.Since < r.Date {
				addf("class %s: %s #%s (%s) escaped check active since %s; strengthen the enforcer and advance since to >= %s",
					c.ID, o.Review, o.Finding, r.Date, c.Since, r.Date)
			}
		}
		if len(c.Occurrences) == 0 {
			addf("class %s has no occurrence; a class starts from a real finding", c.ID)
		}
		switch c.Layer {
		case "structure", "check", "property-test":
			if len(c.Enforcers) == 0 || !defectDateRe.MatchString(c.Since) {
				addf("class %s: layer %s needs enforcers and since", c.ID, c.Layer)
			}
			for _, e := range c.Enforcers {
				if !enforcerExists(root, e) {
					addf("class %s: enforcer %q does not exist; use path or path#symbol", c.ID, e)
				}
			}
		case "manual":
			if len(dates) >= 2 {
				addf("class %s recurred across %d review dates and cannot stay manual; add a structure, check, or property-test enforcer", c.ID, len(dates))
			} else if strings.TrimSpace(c.WhyManual) == "" {
				addf("class %s was seen on %d date(s) and has no check; add one, or say in why_manual what blocks it", c.ID, len(dates))
			}
		default:
			addf("class %s: layer %q must be structure, check, property-test, or manual", c.ID, c.Layer)
		}
	}
	for _, r := range l.Reviews {
		if n := len(filed[r.ID]); r.Complete && n != r.Findings {
			addf("review %s is marked complete, but %d of %d findings are filed", r.ID, n, r.Findings)
		}
	}
	return bad
}

func findingInRange(f string, r defectReview) bool {
	n, err := strconv.Atoi(f)
	return err == nil && n >= 1 && n <= r.Findings
}

// enforcerExists accepts "path" and "path#function". The function must be declared in the file.
func enforcerExists(root, ref string) bool {
	path, fn, hasFn := strings.Cut(ref, "#")
	b, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(path)))
	if err != nil || !hasFn {
		return err == nil
	}
	return regexp.MustCompile(`(?m)^\s*(pub )?(func|fn|def) (\([^)]*\) )?` + regexp.QuoteMeta(fn) + `\b`).Match(b)
}

// repeatLines reports, for each complete review, the share of findings whose class an earlier review had found.
func repeatLines(l *defectLedger) []string {
	date := map[string]string{}
	for _, r := range l.Reviews {
		date[r.ID] = r.Date
	}
	reviews := slices.Clone(l.Reviews)
	sort.SliceStable(reviews, func(i, j int) bool { return reviews[i].Date < reviews[j].Date })
	var out []string
	for _, r := range reviews {
		if !r.Complete {
			continue
		}
		repeats, escaped := map[string]bool{}, map[string]bool{}
		for _, c := range l.Classes {
			known := false
			for _, o := range c.Occurrences {
				known = known || date[o.Review] < r.Date
			}
			for _, o := range c.Occurrences {
				if o.Review == r.ID && known {
					repeats[o.Finding] = true
					if c.Layer != "manual" && c.Since < r.Date {
						escaped[o.Finding] = true
					}
				}
			}
		}
		out = append(out, fmt.Sprintf("INFO [C20 repeat-share] %s: %d of %d findings are of a known class, %d of them got past the check of that class",
			r.ID, len(repeats), r.Findings, len(escaped)))
	}
	return out
}

// defectBaseline is the list of accepted violations. The file has blocks with blank lines between them. The first
// block of entries is the state when the check began: "# legacy: N" gives its size, which only goes down. Every
// other block starts with a comment that gives the reason.
type defectBaseline struct {
	blocks []baselineBlock
}

type baselineBlock struct {
	comments, keys []string
}

var legacyRe = regexp.MustCompile(`^# legacy: (\d+)$`)

func parseBaseline(text string) *defectBaseline {
	b := &defectBaseline{}
	for _, part := range strings.Split(text, "\n\n") {
		var bl baselineBlock
		for _, ln := range strings.Split(part, "\n") {
			if strings.HasPrefix(ln, "#") {
				bl.comments = append(bl.comments, ln)
			} else if strings.TrimSpace(ln) != "" {
				bl.keys = append(bl.keys, ln)
			}
		}
		if len(bl.comments)+len(bl.keys) > 0 {
			b.blocks = append(b.blocks, bl)
		}
	}
	return b
}

func (b *defectBaseline) problems() []string {
	var bad []string
	for i, bl := range b.blocks {
		if i == 0 {
			size := -1
			for _, c := range bl.comments {
				if m := legacyRe.FindStringSubmatch(c); m != nil {
					size, _ = strconv.Atoi(m[1])
				}
			}
			if size != len(bl.keys) {
				bad = append(bad, fmt.Sprintf("the first block has %d lines, but \"# legacy:\" says %d; put a new violation in its own block under a comment with the reason", len(bl.keys), size))
			}
			continue
		}
		if len(bl.keys) > 0 && len(bl.comments) == 0 {
			bad = append(bad, fmt.Sprintf("%q has no comment with the reason above it", bl.keys[0]))
		}
		for _, k := range bl.keys {
			if strings.HasPrefix(k, "D2 ") || strings.HasPrefix(k, "D9 ") {
				bad = append(bad, fmt.Sprintf("%q: accept a lost error in the code, with %q", k, waiverPrefix+"<reason>"))
			}
		}
	}
	return bad
}

// prune drops the keys that are not live. A block that loses all its keys goes away with its reason.
func (b *defectBaseline) prune(live map[string]bool) (text string, dropped int) {
	var parts []string
	for i, bl := range b.blocks {
		var keys []string
		for _, k := range bl.keys {
			if live[k] {
				keys = append(keys, k)
			}
		}
		dropped += len(bl.keys) - len(keys)
		if i > 0 && len(keys) == 0 && len(bl.keys) > 0 {
			continue
		}
		lines := slices.Clone(bl.comments)
		for n, c := range lines {
			if i == 0 && legacyRe.MatchString(c) {
				lines[n] = fmt.Sprintf("# legacy: %d", len(keys))
			}
		}
		parts = append(parts, strings.Join(append(lines, keys...), "\n"))
	}
	return strings.Join(parts, "\n\n") + "\n", dropped
}

// decodeLedger rejects unknown keys, so that a misspelled "complete" does not turn a check off.
func decodeLedger(b []byte, l *defectLedger) error {
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	return d.Decode(l)
}

// runDefectClassGate is C20. It returns the number of FAIL lines.
func runDefectClassGate(rt *repoTypes, prune bool) int {
	fails := 0
	failf := func(format string, a ...any) {
		fails++
		fmt.Printf("FAIL [C20 "+format+"\n", a...)
	}
	var ledger defectLedger
	if b, err := os.ReadFile(filepath.Join(rt.root, defectLedgerPath)); err != nil {
		failf("defect-ledger] %v", err)
	} else if err := decodeLedger(b, &ledger); err != nil {
		failf("defect-ledger] %s: %v", defectLedgerPath, err)
	} else {
		for _, m := range validateLedger(rt.root, &ledger) {
			failf("defect-ledger] %s", m)
		}
		for _, ln := range repeatLines(&ledger) {
			fmt.Println(ln)
		}
	}
	for i, e := range rt.errs {
		if i == 5 {
			break
		}
		failf("class-scan] cannot check all code: %s", e)
	}

	scan := runClassScan(rt)
	for _, d := range []string{"D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "D10", "D11", "D12", "D13", "D14", "D15", "D16"} {
		if scan.checked[d] == 0 {
			failf("class-scan] %s checked nothing; the check no longer matches the code", d)
		}
	}
	path := filepath.Join(rt.root, defectBaselinePath)
	raw, err := os.ReadFile(path)
	if err != nil {
		failf("defect-baseline] %v", err)
	}
	base := parseBaseline(string(raw))
	for _, m := range base.problems() {
		failf("defect-baseline] %s", m)
	}
	accepted, live := map[string]bool{}, map[string]bool{}
	for _, bl := range base.blocks {
		for _, k := range bl.keys {
			accepted[k] = true
		}
	}
	fresh := 0
	for _, h := range scan.hits {
		id := h.Check + " " + h.Key
		live[id] = true
		if !accepted[id] {
			fresh++
			failf("%s] %s %s: %s. %s", classNames[h.Check], h.Pos, h.Key, h.Text, classAdvice[h.Check])
		}
	}
	switch {
	case prune && (err != nil || len(rt.errs) > 0):
		failf("defect-baseline] not pruned: the code was not checked completely")
	case prune:
		text, dropped := base.prune(live)
		if werr := os.WriteFile(path, []byte(text), 0o644); werr != nil {
			failf("defect-baseline] %v", werr)
		}
		fmt.Printf("INFO [C20 defect-baseline] deleted %d fixed line(s)\n", dropped)
	default:
		for k := range accepted {
			if !live[k] {
				failf("defect-baseline] %q is fixed; run: go run ./scripts --classes --prune-baseline", k)
			}
		}
	}
	if fails == 0 {
		fmt.Printf("PASS [C20 defect-classes] (%d classes; checked D1=%d fields D2=%d calls D3=%d inputs D4=%d builders D5=%d decisions D6=%d lists D7=%d cuts D8=%d loops D9=%d results D10=%d outcomes D11=%d names D12=%d logs D13=%d functions D14=%d parameters D15=%d shell lines D16=%d test locks; %d known violations)\n",
			len(ledger.Classes), scan.checked["D1"], scan.checked["D2"], scan.checked["D3"], scan.checked["D4"], scan.checked["D5"], scan.checked["D6"], scan.checked["D7"], scan.checked["D8"], scan.checked["D9"], scan.checked["D10"], scan.checked["D11"], scan.checked["D12"], scan.checked["D13"], scan.checked["D14"], scan.checked["D15"], scan.checked["D16"], len(scan.hits)-fresh)
	}
	return fails
}

var classNames = map[string]string{
	"D1":  "D1 unwired-field",
	"D2":  "D2 lost-error",
	"D3":  "D3 entry-parity",
	"D4":  "D4 canonical-builder",
	"D5":  "D5 half-vocabulary",
	"D6":  "D6 twin-lists",
	"D7":  "D7 split-character",
	"D8":  "D8 unread-end",
	"D9":  "D9 unread-error",
	"D10": "D10 half-outcome",
	"D11": "D11 unknown-name",
	"D12": "D12 own-file-writer",
	"D13": "D13 twin-code",
	"D14": "D14 idle-parameter",
	"D15": "D15 dropped-status",
	"D16": "D16 timed-release",
}

var classAdvice = map[string]string{
	"D1":  "Set the field on every production path, or delete it with the code behind it; if only a test may set it, put \"// " + seamPrefix + "<reason>\" on the field",
	"D2":  "Return or record the error; if losing it is correct, put \"" + waiverPrefix + "<reason>\" on the line above",
	"D3":  "Set the field here too; if this entry must differ, add its line to " + defectBaselinePath + " in a new block under a comment with the reason",
	"D4":  "Construct the struct through its exported New<TypeName> builder instead of a composite literal or zero-value var",
	"D5":  "Normalize the name with the function that reads the synonym table, or list every name",
	"D6":  "Call one function for the rule; if the lists have different purposes, add the line to " + defectBaselinePath + " in a new block under a comment with the reason",
	"D7":  "Cut the text with verify.ClipHead or verify.ClipTail; if no reader can see half a character, put \"" + byteCutWaiver + "<reason>\" on the line above",
	"D8":  "After the loop, read x.Err() and report it; for lines in memory use bytes.Lines, which has no line limit and no error",
	"D9":  "Return or report the error; if the empty result is correct, put \"" + waiverPrefix + "<reason>\" on the line above",
	"D10": "Ask verify.OutcomeOf or a function that uses it, or name every verdict of the outcome",
	"D12": "Call proc.AppendLine for a log, and proc.WriteJSON for a document",
	"D15": "Report the failure; if the empty result is correct, put \"# best-effort: <reason>\" on this line or the line above",
	"D16": "Open the lock from the callback of proc." + lockWaitHook + ", which runs when the tested code starts to wait",
	"D14": "Delete the parameter; if the function should use it, that is the defect to fix",
	"D13": "Move the steps to one function that both call; if the copies must be free to differ, add the line to " + defectBaselinePath + " in a new block under a comment with the reason",
	"D11": "Use a name of the set, or add the name to its table (verdicts: internal/verify/verdict_names.go); if it is no verdict of a candidate, add the line to " + defectBaselinePath + " in a new block under a comment with the reason",
}

// runClassSelftest checks C20 on small copies of past defects and on their fixed forms.
func runClassSelftest() int {
	tmp, err := os.MkdirTemp("", "karsi-c20-")
	if err != nil {
		fmt.Println("SELFTEST FAIL:", err)
		return 1
	}
	defer os.RemoveAll(tmp)
	bad := 0
	expect := func(name string, ok bool, detail any) {
		if !ok {
			bad++
			fmt.Printf("SELFTEST FAIL: %s: %v\n", name, detail)
		}
	}
	scanOf := func(name string, files map[string]string) []string {
		root := filepath.Join(tmp, name)
		for p, src := range files {
			fp := filepath.Join(root, p)
			_ = os.MkdirAll(filepath.Dir(fp), fs.ModePerm)
			_ = os.WriteFile(fp, []byte(src), 0o644)
		}
		rt := loadRepoTypes(root)
		expect(name+" fixture compiles", len(rt.errs) == 0, rt.errs)
		var keys []string
		for _, h := range runClassScan(rt).hits {
			keys = append(keys, h.Check+" "+h.Key)
		}
		return keys
	}

	got := scanOf("bad", classFixture(false))
	want := []string{
		"D1 lib.Clock.Sleep",
		"D1 lib.ScreenConfig.CaseSpecs",
		"D1 lib.tally.Seen",
		"D10 lib.isLoss -> v oneSlow",
		"D11 JobRow.State lost",
		"D11 JobRow.State parked",
		"D11 stage link",
		"D11 verdict LOST_BADLY",
		"D12 lib.logLine",
		"D12 lib.saveDoc",
		"D13 lib.ratio -> sumWeighted",
		"D13 lib.scoreOf ~ lib.sumWeighted",
		"D13 lib.spanOf ~ lib.spanSize",
		"D14 lib.grid(dense)",
		"D14 lib.share(strict)",
		"D15 scripts/gate.sh -> bad=$(gofmt -l .",
		"D16 lib.TestLockWait",
		"D16 lib.TestLockWait #2",
		"D2 lib.PersistReview -> InsertReview",
		"D2 lib.leaveGPU -> Run",
		"D2 lib.leaveGPU -> RunHook",
		"D2 lib.leaveGPU -> RunHook #2",
		"D2 lib.readCounts -> Unmarshal",
		"D2 lib.saveState -> InsertReview",
		"D2 lib.saveState -> InsertReview #2",
		"D2 lib.saveState -> InsertReview #3",
		"D2 lib.saveState -> InsertReview #4",
		"D2 lib.saveState -> InsertReview #5",
		"D2 lib.saveState -> Rename",
		"D2 lib.swallow -> InsertReview",
		"D3 lib.JobConfig.RunID @ main.jobC",
		"D3 lib.ScreenConfig.EvolvedRules @ main.cmdLate",
		"D3 lib.ScreenConfig.EvolvedRules @ main.cmdScreen",
		"D4 lib.QueryRequest @ main",
		"D4 lib.QueryRequest @ main.cmdBypassBuilder",
		"D4 lib.QueryRequest @ main.cmdBypassBuilder #2",
		"D5 lib.isWrong -> v",
		"D5 lib.isWrong -> v #2",
		"D6 lib.isAsm ~ lib.isLowered",
		"D7 lib.clip -> s",
		"D7 lib.clip -> s #2",
		"D7 lib.clip -> s #3",
		"D7 lib.clip -> s #4",
		"D7 lib.clip -> s #5",
		"D7 lib.clip -> s #6",
		"D8 lib.countLines -> sc",
		"D9 lib.countReviews -> readCounts",
		"D9 lib.countReviews -> readCounts #2",
	}
	expect("past defects are found", slices.Equal(got, want), got)
	got = scanOf("good", classFixture(true))
	expect("fixed code is clean", len(got) == 0, got)

	root := filepath.Join(tmp, "good")
	good := func() *defectLedger {
		return &defectLedger{
			Schema:  "karsi-defect-classes/v1",
			Reviews: []defectReview{{ID: "r1", Date: "2026-12-27", Commit: "a", Findings: 2}, {ID: "r2", Date: "2026-12-29", Commit: "b", Findings: 2, Complete: true, OneOffs: []string{"2"}}},
			Classes: []defectClass{{ID: "lost-error", Property: "p", Layer: "check", Since: "2026-12-29", Enforcers: []string{"internal/lib/lib.go#InsertReview"},
				Occurrences: []defectOccurrence{{Review: "r1", Finding: "1", What: "w", MissedBy: "m", Status: "fixed"}, {Review: "r2", Finding: "1", What: "w", MissedBy: "m", Status: "fixed"}}}},
		}
	}
	expect("a correct ledger passes", len(validateLedger(root, good())) == 0, validateLedger(root, good()))
	escaped := good()
	escaped.Classes[0].Since = "2026-12-28"
	line := strings.Join(repeatLines(escaped), "\n")
	expect("the repeat share counts known classes", strings.Contains(line, "r2: 1 of 2 findings are of a known class, 1 of them"), line)
	singleDateManual := func(why string) *defectLedger {
		l := good()
		l.Classes[0].Layer = "manual"
		l.Classes[0].WhyManual = why
		l.Classes[0].Occurrences = l.Classes[0].Occurrences[:1]
		l.Reviews[1].OneOffs = append(l.Reviews[1].OneOffs, "1")
		return l
	}
	expect("single-date manual class with why_manual passes", len(validateLedger(root, singleDateManual("hard"))) == 0, validateLedger(root, singleDateManual("hard")))
	if probs := validateLedger(root, singleDateManual("")); len(probs) == 0 || !strings.Contains(strings.Join(probs, "\n"), "why_manual") {
		expect("ledger with manual without reason is rejected for why_manual", false, probs)
	}
	multiManual := good()
	multiManual.Classes[0].Layer = "manual"
	multiManual.Classes[0].WhyManual = "hard"
	if probs := validateLedger(root, multiManual); len(probs) == 0 || !strings.Contains(strings.Join(probs, "\n"), "recurred across 2 review dates") {
		expect("ledger with manual on >=2 dates is rejected for recurrence", false, probs)
	}
	for name, breakIt := range map[string]func(*defectLedger){
		"no missed_by":                    func(l *defectLedger) { l.Classes[0].Occurrences[1].MissedBy = "" },
		"missing enforcer":                func(l *defectLedger) { l.Classes[0].Enforcers = []string{"internal/lib/lib.go#Gone"} },
		"repeat without layer":            func(l *defectLedger) { l.Classes[0].Layer = "" },
		"open finding in complete review": func(l *defectLedger) { l.Classes[0].Occurrences[1].Status = "open" },
		"unescalated post-check escape":   func(l *defectLedger) { l.Classes[0].Since = "2026-12-28" },
		"unfiled finding":                 func(l *defectLedger) { l.Reviews[1].OneOffs = nil },
		"wrong finding number":            func(l *defectLedger) { l.Classes[0].Occurrences[0].Finding = "99" },
		"renamed enforcer":                func(l *defectLedger) { l.Classes[0].Enforcers = []string{"internal/lib/lib.go#InsertRev"} },
		"empty ledger":                    func(l *defectLedger) { l.Classes = nil },
	} {
		l := good()
		breakIt(l)
		expect("ledger with "+name+" is rejected", len(validateLedger(root, l)) > 0, "accepted")
	}

	// The gate itself: a listed violation passes, a new one fails, a fixed one must leave the baseline.
	gate := func(name, baseline string) int {
		b, _ := json.Marshal(good())
		_ = os.MkdirAll(filepath.Join(tmp, name, "docs"), fs.ModePerm)
		_ = os.WriteFile(filepath.Join(tmp, name, defectLedgerPath), b, 0o644)
		_ = os.WriteFile(filepath.Join(tmp, name, defectBaselinePath), []byte(baseline), 0o644)
		stdout := os.Stdout
		os.Stdout, _ = os.Open(os.DevNull)
		defer func() { os.Stdout = stdout }()
		return runDefectClassGate(loadRepoTypes(filepath.Join(tmp, name)), false)
	}
	list := func(keys ...string) string {
		return fmt.Sprintf("# legacy: %d\n%s\n", len(keys), strings.Join(keys, "\n"))
	}
	all := list(want...)
	expect("known violations pass", gate("bad", all) == 0, "failed")
	expect("a new violation fails", gate("bad", list(want[1:]...)) == 1, "passed")
	expect("a fixed violation must leave the baseline", gate("good", list(want[0])) == 1, "passed")
	at := slices.Index(want, "D8 lib.countLines -> sc") // D2 and D9 take their reason in the code
	last := want[at]
	rest := slices.Delete(slices.Clone(want), at, at+1)
	expect("a new line without a reason fails", gate("bad", list(rest...)+"\n"+last+"\n") == 1, "passed")
	expect("a new line with a reason passes", gate("bad", list(rest...)+"\n# reason\n"+last+"\n") == 0, "failed")
	text, _ := parseBaseline(list(want[0], want[1]) + "\n# reason\n" + last + "\n").prune(map[string]bool{want[1]: true, last: true})
	expect("prune keeps a reason with its line", text == list(want[1])+"\n# reason\n"+last+"\n", text)
	expect("an unknown ledger key fails", decodeLedger([]byte(`{"compelte":true}`), &defectLedger{}) != nil, "passed")
	_ = os.MkdirAll(filepath.Join(tmp, "empty", "internal", "lib"), fs.ModePerm)
	_ = os.WriteFile(filepath.Join(tmp, "empty", "internal", "lib", "lib.go"), []byte("package lib\n\nfunc InsertReview() {}\n"), 0o644)
	expect("a scan that checks nothing fails", gate("empty", list()) == 15, "passed")
	if bad == 0 {
		fmt.Println("selftest OK (C20)")
	}
	return min(bad, 1)
}

// classFixture reduces the CaseSpecs, persistReview, saveSearchState, and cmdScreen defects of December 2026.
func classFixture(fixed bool) map[string]string {
	pick := func(bad, good string) string {
		if fixed {
			return good
		}
		return bad
	}
	return map[string]string{
		"go.mod": "module demo\n\ngo 1.26\n",
		"scripts/gate.sh": "#!/bin/sh\nbad=$(gofmt -l . " + pick("|| true)", ") || exit 1") + `
seen=$(grep -c x list || true)
out=$(./gate.sh bad || true) # best-effort: the bad fixture must fail
`,
		"internal/lib/lib.go": `package lib

import (
	"bufio"
	"encoding/json"
	"os"
	"os/exec"
	"strings"
)

type ScreenConfig struct {
	Path         string
	CaseSpecs    map[int]int
	EvolvedRules []string
}

func InsertReview() error { return os.WriteFile("review", nil, 0o644) }

func PersistReview() (ok bool, err error) {
` + pick(`	if err := InsertReview(); err == nil {
		ok = true
	}
	return ok, nil
`, `	if err := InsertReview(); err != nil {
		return false, err
	}
	return true, nil
`) + `}

func saveState() {
` + pick(`	_ = InsertReview()
	InsertReview()
	defer InsertReview()
	var err error
	if err = InsertReview(); err == nil {
		println("saved")
	}
	_ = os.Rename("a", "b") // best-effort: this comment covers its own line only
	_ = InsertReview()
	_ = os.Rename("a", "b")
`, `	// best-effort: the next save writes the same state again
	_ = InsertReview()
`) + `}

func swallow() error {
	if err := InsertReview(); err != nil {
		return ` + pick("nil", "err") + `
	}
	return nil
}

func readCounts(b []byte) (map[string]int, error) {
	var m map[string]int
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, ` + pick("nil", "err") + `
	}
	return m, nil
}

func countReviews() int {
` + pick(`	m, _ := readCounts([]byte{1})
	var n, _ = readCounts([]byte{1})
	return len(m) + len(n)
`, `	// best-effort: the count is only shown
	m, _ := readCounts([]byte{1})
	n, err := readCounts([]byte{1})
	if err != nil {
		return -1
	}
	return len(m) + len(n)
`) + `}

// JobRow is a stored record: the caller may ignore it.
type JobRow struct {
	ExitCode int
	State    string
}

type Clock struct {
	Now   func() int // test seam: a test sets the time
	Sleep func() ` + pick("// test seam: no test sets it, so it is dead", "// test seam: a test counts the waits") + `
}

func Wait(c Clock) int { if c.Sleep != nil { c.Sleep() }; if c.Now != nil { return c.Now() }; return 0 }

var JobRowStates = []string{"queued", "done"}

func Enqueue() (JobRow, error) {
	j := JobRow{State: "` + pick("parked", "queued") + `"}
	if len(os.Args) == 0 {
		j.State = "` + pick("lost", "done") + `"
	}
	return j, nil
}

func openChildLog() error { // the output of a child is no copy
	f, err := os.OpenFile("log", os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	if _, err := f.WriteString("start"); err != nil {
		return err
	}
	cmd := exec.Command("true")
	cmd.Stdout = f
	return cmd.Run()
}

func saveDoc(v any) error {
` + pick(`	b, _ := json.Marshal(v)
	return os.WriteFile("doc", append(b, '\n'), 0o644)
`, `	b, err := json.Marshal(v)
	if err != nil || len(b) > 9 {
		return err
	}
	return os.WriteFile("doc", b, 0o644)
`) + `}

func logLine(b []byte) error {
` + pick(`	f, err := os.OpenFile("log", os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	_, err = f.Write(b)
	return err
`, `	return os.WriteFile("log", b, 0o644)
`) + `}

type RunResult struct {
	ExitCode int
	Stderr   []byte
}

func RunHook() (RunResult, error) { return RunResult{ExitCode: 1, Stderr: []byte("x")}, nil }

func leaveGPU() error {
	if _, err := Enqueue(); err != nil {
		return err
	}
` + pick(`	_, _ = RunHook()
	_ = exec.Command("true").Run()
	_, err := RunHook()
	return err
`, `	if err := exec.Command("true").Run(); err != nil {
		return err
	}
	res, err := RunHook()
	if err == nil && res.ExitCode != 0 {
		return os.ErrInvalid
	}
	return err
`) + `}

func retry() error {
	for range 3 {
		if err := InsertReview(); err == nil {
			return nil
		}
	}
	return os.ErrInvalid
}

type raw struct{ Name string }

func decode(b []byte) string {
	var r raw
	if err := json.Unmarshal(b, &r); err != nil || swallow() != nil || retry() != nil {
		return ""
	}
	return r.Name
}

func Fill(c *ScreenConfig) { c.EvolvedRules = []string{decode(nil)}` + pick("", "; c.CaseSpecs = map[int]int{}") + ` }

type QueryRequest struct {
	Scope string
}

type tally struct{ Seen int }

func tallySize() (int, error) {
	t := &tally{` + pick("", "Seen: 1") + `}
	b, err := json.Marshal(t) // an encoder sets no field
	return len(b) + t.Seen, err
}

type JobConfig struct {
	Path  string
	RunID string
	Rules []string
}

func BuildJob(p string) JobConfig { return JobConfig{Path: p, Rules: []string{p}} }

func Submit(c JobConfig) int { return len(c.Path) + len(c.RunID) + len(c.Rules) }

func NewQueryRequest(scope string) QueryRequest { return QueryRequest{Scope: scope} }

var nameSynonyms = map[string]string{"FAIL_A": "WRONG", "FAIL_B": "WRONG"}

type outcome int

const (
	oneFast outcome = iota + 1
	oneSlow
	oneWrong
)

var verdictOutcomes = map[string]outcome{"WON": oneFast, "LOST": oneSlow, "LOST_TAIL": oneSlow, "LOST_PARENT": oneSlow, "WRONG": oneWrong}
var stageVerdicts = map[string]string{"build": "WRONG"}

type report struct{ Verdict, ErrorStage string }

func isLoss(v string) bool {
	switch v { // the cases of one switch split an outcome on purpose
	case "LOST":
		return true
	case "LOST_TAIL", "LOST_PARENT":
		return true
	}
` + pick(`	return v == "LOST" || v == "LOST_PARENT"
`, `	return verdictOutcomes[v] == oneSlow || v == "LOST"
`) + `}

func judge(v string) report {
	r := report{Verdict: "WON"}
	if isLoss(v) || stageVerdicts[v] != "" {
		r.Verdict, r.ErrorStage = "` + pick("LOST_BADLY", "LOST") + `", "` + pick("link", "build") + `"
	}
	return r
}

func canonical(v string) string {
	if n, ok := nameSynonyms[v]; ok {
		return n
	}
	return v
}

type box struct{ max int }

func countLines(s string) (n int) {
	sc := bufio.NewScanner(strings.NewReader(s))
	for n < 100 && sc.Scan() {
		n++
	}
` + pick("", `	if sc.Err() != nil {
		return -1
	}
`) + `	return n
}

func clip(s string, n int, b box) string {
	keep := n
	if keep <= 0 {
		keep = 80
	}
	sep, id := strings.IndexByte(s, '='), s[:8]
	for i := range s {
		if s[i] == ' ' {
			return s[:i] + s[:sep] + id
		}
	}
	// byte-cut: this comment covers its own line only
	head := s[:64]
	var limit = 80
` + pick(`	head += s[0:n] + s[:limit] + func(m int) string { return s[:m] }(9)
	return head + s[:keep] + s[len(s)-n:] + s[:min(len(s), b.max)]
`, `	return head + clipHead(s, keep) + clipHead(s, limit+b.max)
`) + `}

func clipHead(s string, n int) string {
	for n > 0 && s[n]&0xC0 == 0x80 {
		n--
	}
	return s[:n]
}

func isAsm(ext string) bool {
	switch ext {
	case ".a", ".b", ".c", ".d", ".e", ".g":
		return true
	}
	return false
}

func isLowered(ext string) bool {
` + pick(`	for _, e := range []string{".a", ".b", ".c", ".d", ".e", ".f"} {
		if e == ext {
			return true
		}
	}
	return false
`, `	return isAsm(ext) || ext == ".f"
`) + `}

func viaWrapper(v string) string { return canonical("" + v) }

func sumWeighted(xs, ws []int) int {
	total, weight := 0, 0
	for i, x := range xs {
		if i < len(ws) && ws[i] > 0 {
			total += x * ws[i]
			weight += ws[i]
		} else if x > 0 {
			total += x
			weight++
		}
	}
	if weight == 0 || total < 0 {
		return 0
	}
	return total / weight
}

func scoreOf(costs, shares []int) int {
` + pick(`	acc, div := 0, 0
	for k, c := range costs {
		if k < len(shares) && shares[k] > 0 {
			acc += c * shares[k]
			div += shares[k]
		} else if c > 0 {
			acc += c
			div++
		}
	}
	if div == 0 || acc < 0 {
		return 0
	}
	return acc / div
`, `	return sumWeighted(costs, shares) / 2
`) + `}

func share(costs []int, ` + pick("strict bool", "_ bool") + `) int { return len(costs) }

func grid(costs []int, dense bool) int {
	if dense {
		return len(costs) * 2
	}
	return len(costs)
}

func ratio(costs, weights []int) int { return ` + pick("", "1 + ") + `sumWeighted(costs, weights) }

type span struct{ Lo, Hi, Step, Base, Size, Unit, Skip, Pad int }

type window struct{ Lo, Hi, Step, Base, Size, Unit, Skip, Pad int }

func spanOf(w window) span {
	return span{Lo: w.Lo, Hi: w.Hi, Step: w.Step, Base: w.Base, Size: w.Size, Unit: w.Unit, Skip: w.Skip, Pad: w.Pad}
}

func spanSize(v window) int {
	s := ` + pick("span{Lo: v.Lo, Hi: v.Hi, Step: v.Step, Base: v.Base, Size: v.Size, Unit: v.Unit, Skip: v.Skip, Pad: v.Pad}", "spanOf(v)") + `
	return s.Hi - s.Lo + s.Step + s.Base + s.Size + s.Unit + s.Skip + s.Pad
}

func isWrong(v string) bool {
` + pick(`	switch v {
	case "WRONG":
		return true
	}
	return v == "FAIL_A" || v == "OTHER"
`, `	n := viaWrapper(v)
	switch canonical(v) {
	case "WRONG":
		return true
	}
	return n == "WRONG" || v == "FAIL_A" || v == "FAIL_B" || v == "WRONG" || v == "OTHER"
`) + `}

func Screen(c ScreenConfig) int { if judge(c.Path).Verdict == judge("").ErrorStage || isWrong(c.Path) || isLowered(c.Path) || clip(c.Path, 9, box{max: 9}) == "" || clipHead(c.Path, 1) == "" || countLines(c.Path) < 0 || countReviews() < 0 { return 1 }; saveState(); if Wait(Clock{}) != 0 || openChildLog() != nil || logLine(nil) != nil || saveDoc(nil) != nil { return 2 }; _, _ = readCounts([]byte{1}); if leaveGPU() != nil { return 0 }; if n, err := tallySize(); err != nil || n == 0 { return 3 }; return share([]int{1}, true) + share([]int{1}, false) + grid([]int{1}, false) + grid([]int{1}, ` + pick("false", "c.Path != \"\"") + `) + scoreOf(nil, nil) + ratio(nil, nil) + spanOf(window{Lo: 1, Hi: 2, Step: 3, Base: 4, Size: 5, Unit: 6, Skip: 7, Pad: 8}).Lo + spanSize(window{}) + len(c.CaseSpecs) + len(c.EvolvedRules) + len(c.Path) }
`,
		"internal/lib/lib_test.go": `package lib

import (
	"testing"
	"time"
)

func TestLockWait(t *testing.T) {
	_, unlock, _ := LockSlot("7")
` + pick(`	time.AfterFunc(time.Second, unlock)
	go func() {
		time.Sleep(time.Second)
		unlock()
	}()
`, `	WithLockContendedHook(func() { time.AfterFunc(time.Second, unlock) })
`) + `	go func() { // it holds the lock itself
		_, unlock, _ := LockSlot("7")
		time.Sleep(time.Second)
		unlock()
	}()
}

func TestWait(t *testing.T) {
	c := Clock{Now: func() int { return 1 }}
` + pick("", "	c.Sleep = func() {}\n") + `	if Wait(c) != 1 {
		t.Fatal("time")
	}
}
`,
		"cmd/app/main.go": `package main

import "demo/internal/lib"

var wide = ` + pick(`lib.QueryRequest{Scope: "b"}`, `lib.NewQueryRequest("b")`) + `

func cmdBypassBuilder() int {
	q := ` + pick(`lib.QueryRequest{Scope: "a"}`, `lib.NewQueryRequest("a")`) + `
` + pick("	r := new(lib.QueryRequest)\n", "	r := wide\n") + `	return len(q.Scope) + len(r.Scope) + len(wide.Scope)
}

func cmdScreen() int {
	return lib.Screen(lib.ScreenConfig{Path: "a"` + pick("", `, EvolvedRules: rules(), CaseSpecs: specs()`) + `})
}

func cmdRun() int {
	return lib.Screen(lib.ScreenConfig{Path: "a", EvolvedRules: rules()` + pick("", `, CaseSpecs: specs()`) + `})
}

func cmdTune() int {
	c := lib.ScreenConfig{Path: "a"` + pick("", `, CaseSpecs: specs()`) + `}
	c.EvolvedRules = rules()
	return lib.Screen(c)
}

func cmdLate() int {
	var c lib.ScreenConfig
	c.Path = "a"
` + pick("", "	c.EvolvedRules, c.CaseSpecs = rules(), specs()\n") + `	return lib.Screen(c)
}

func cmdShared() int {
	c := lib.ScreenConfig{Path: "a"}
	lib.Fill(&c)
	return lib.Screen(c)
}

// These entries start from a builder. The builder is no entry, and what it sets (Rules) counts for each caller.
func jobA() int { c := lib.BuildJob("a"); c.RunID = "1"; return lib.Submit(c) }
func jobB() int { c := lib.BuildJob("b"); c.RunID = "2"; return lib.Submit(c) }
func jobC() int { c := lib.BuildJob("c"); c.Path = "d"` + pick("", `; c.RunID = "3"`) + `; return lib.Submit(c) }

func rules() []string    { return nil }
func specs() map[int]int { return nil }

func main() {
	ok, err := lib.PersistReview()
	println(ok, err != nil, cmdBypassBuilder(), cmdScreen(), cmdRun(), cmdTune(), cmdLate(), cmdShared(), jobA(), jobB(), jobC())
}
`,
	}
}
