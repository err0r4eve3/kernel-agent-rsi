package adapter

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

var reFailedCaseID = regexp.MustCompile(`(?i)\bcase[_\s]*(\d+)\b`)

// ParseNamedFailedCases extracts specific uncached case IDs mentioned in a batch check diagnostic
// (e.g. "check-multi failed: case6.out0[B]: ... | case9.out0[A]: ...") so T1 reports the true
// failing case rather than blaming the first uncached case in the batch.
func ParseNamedFailedCases(diag string, uncached []int) []int {
	if diag == "" || len(uncached) == 0 {
		return nil
	}
	allow := make(map[int]bool, len(uncached))
	for _, cid := range uncached {
		allow[cid] = true
	}
	seen := make(map[int]bool)
	var out []int
	for _, m := range reFailedCaseID.FindAllStringSubmatch(diag, -1) {
		if len(m) < 2 {
			continue
		}
		cid, err := strconv.Atoi(m[1])
		if err == nil && allow[cid] && !seen[cid] {
			seen[cid] = true
			out = append(out, cid)
		}
	}
	return out
}

// oracleDirIn is the {oracle_dir} inside an evaluator state dir.
func oracleDirIn(evalStateDir string) string { return filepath.Join(evalStateDir, "oracles") }

// batchOraclePath is the file check_multi_cmd writes for one case into {oracle_dir}.
func batchOraclePath(oracleDir string, caseID, seed int) string {
	return filepath.Join(oracleDir, fmt.Sprintf("case_%d_seed_%d.oracle.json", caseID, seed))
}

func errBatchOracleOut() error {
	return setupf("adapter spec: check_multi_cmd cannot use {oracle_out}; write {oracle_dir}/case_<case>_seed_<seed>.oracle.json")
}

// prepareChecks locates pass stamps and seeds the per-case verdict maps.
func (r *multiRun) prepareChecks() {
	binaryID := binaryIdentity(r.srcSHA, r.nativeSig)
	activeCheck := r.spec.CheckMultiCmd
	if len(activeCheck) == 0 {
		activeCheck = r.spec.CheckCmd
	}
	activeRef := r.spec.ReferenceMultiCmd
	if len(activeRef) == 0 {
		activeRef = r.spec.ReferenceCmd
	}
	if r.usesOracleDir() {
		r.oracleDir = filepath.Join(oracleDirIn(r.evalStateDir), oracleScopeKey(binaryID, *r.mode, r.checkFP, activeCheck, activeRef, r.spec.SanitizerCmd))
		if r.baseVars != nil {
			r.baseVars["oracle_dir"] = r.oracleDir
		}
		_ = os.MkdirAll(r.oracleDir, 0o755)
	}
	r.checkStamps = map[int]string{}
	r.checkCachedMap = map[int]bool{}
	r.oraclePaths = map[int]string{}
	for _, cid := range r.cases {
		cSeed := *r.seed + cid
		stamp, oracle := checkStampPaths(r.evalStateDir, checkStampKey(binaryID, cid, *r.mode, cSeed, r.checkFP, activeCheck, activeRef, r.spec.SanitizerCmd))
		if r.usesOracleDir() { // file name convention of check_multi_cmd harnesses
			oracle = batchOraclePath(r.oracleDir, cid, cSeed)
		}
		r.checkStamps[cid] = stamp
		r.oraclePaths[cid] = oracle
		cached := false
		if !r.spec.RecheckEveryMeasure && r.hasCheckGate() {
			if _, serr := os.Stat(stamp); serr == nil {
				cached = !r.wantsOracle() || nonEmptyFile(oracle)
			}
		}
		r.checkCachedMap[cid] = cached
		if !cached {
			r.uncached = append(r.uncached, cid)
		}
	}
	r.correctMap = map[int]bool{}
	r.checkErrMap = map[int]string{}
	r.stageMap = map[int]string{}
	r.sanitizerPassedMap = map[int]*bool{}
	r.sanitizerErrMap = map[int]string{}
	r.hotPathAllocs = nil
	r.hotPathAllocsMap = map[int]*int{}
	for _, cid := range r.cases {
		r.correctMap[cid] = true
		if r.checkCachedMap[cid] && len(r.spec.SanitizerCmd) > 0 {
			ok := true
			r.sanitizerPassedMap[cid] = &ok
		}
	}
}

func (r *multiRun) hasCheckGate() bool {
	return len(r.spec.CheckCmd) > 0 || len(r.spec.CheckMultiCmd) > 0 || len(r.spec.SanitizerCmd) > 0
}

// usesOracleDir reports that check_multi_cmd publishes oracle samples into {oracle_dir}.
func (r *multiRun) usesOracleDir() bool {
	return len(r.spec.CheckMultiCmd) > 0 && usesVar(r.spec.CheckMultiCmd, "oracle_dir")
}

// wantsOracle reports that the configured check command promises oracle samples.
func (r *multiRun) wantsOracle() bool {
	if len(r.spec.CheckMultiCmd) > 0 {
		return r.usesOracleDir()
	}
	return usesVar(r.spec.CheckCmd, "oracle_out")
}

func (r *multiRun) reject(cid int, stage, diag string) {
	r.correctMap[cid] = false
	r.stageMap[cid] = stage
	r.checkErrMap[cid] = diag
}

// check verifies uncached cases (one check_multi_cmd subprocess if configured).
func (r *multiRun) check() error {
	if usesVar(r.spec.CheckMultiCmd, "oracle_out") {
		return errBatchOracleOut()
	}
	if len(r.uncached) == 0 || (len(r.spec.CheckMultiCmd) == 0 && len(r.spec.CheckCmd) == 0) {
		return nil
	}
	if r.wantsOracle() {
		for _, cid := range r.uncached {
			_ = os.Remove(r.oraclePaths[cid])
		}
	}
	run := r.checkEach
	if len(r.spec.CheckMultiCmd) > 0 {
		run = r.checkBatch
	}
	if err := run(); err != nil {
		return err
	}
	for _, cid := range r.uncached {
		if r.correctMap[cid] && r.wantsOracle() && !nonEmptyFile(r.oraclePaths[cid]) {
			return errNoOracle(r.oraclePaths[cid])
		}
	}
	return nil
}

func (r *multiRun) checkBatch() error {
	uParts := make([]string, len(r.uncached))
	for i, c := range r.uncached {
		uParts[i] = strconv.Itoa(c)
	}
	kVars := cloneVars(r.baseVars)
	kVars["cases"] = strings.Join(uParts, ",")
	kOut, kErr, err := r.runStep(r.spec.CheckMultiCmd, kVars)
	if n := parseCheckHotPathAllocs(kOut); n != nil {
		r.hotPathAllocs = n
	}
	if r.fatal(err) {
		return err
	}
	if err != nil {
		r.batchCheckFailed = true
		diag := stepDiag(kErr, kOut, err)
		targets := ParseNamedFailedCases(diag, r.uncached)
		if len(targets) == 0 {
			targets = r.uncached
		}
		failed := make(map[int]bool, len(targets))
		for _, cid := range targets {
			failed[cid] = true
			r.reject(cid, classifyCheckErrorStage(diag), diag)
		}
		passedByResult := parseBatchCheckPassedCases(kOut, kErr, r.uncached)
		for _, cid := range r.uncached {
			if failed[cid] {
				continue
			}
			verifiedPass := passedByResult[cid] || (r.usesOracleDir() && nonEmptyFile(r.oraclePaths[cid]))
			if !verifiedPass {
				r.reject(cid, "check", "batch check failed before verifying case: "+diag)
			}
		}
	}
	return nil
}

// parseBatchCheckPassedCases extracts per-case passed=true proofs from structured JSON lines
// emitted by complete-traversal batch checkers (e.g. {"results":[{"case":1,"passed":true},...]}).
func parseBatchCheckPassedCases(stdout, stderr []byte, uncached []int) map[int]bool {
	out := map[int]bool{}
	allow := make(map[int]bool, len(uncached))
	for _, cid := range uncached {
		allow[cid] = true
	}
	nonFinite := strings.NewReplacer(": Infinity", ": null", ": -Infinity", ": null", ": NaN", ": null", ":Infinity", ":null", ":-Infinity", ":null", ":NaN", ":null")
	for _, stream := range [][]byte{stdout, stderr} {
		for _, ln := range strings.Split(strings.TrimSpace(string(stream)), "\n") {
			ln = strings.TrimSpace(ln)
			if !strings.HasPrefix(ln, "{") {
				continue
			}
			ln = nonFinite.Replace(ln)
			var doc struct {
				Results []struct {
					Case   int  `json:"case"`
					Passed bool `json:"passed"`
				} `json:"results"`
			}
			if json.Unmarshal([]byte(ln), &doc) == nil && len(doc.Results) > 0 {
				for _, item := range doc.Results {
					if allow[item.Case] && item.Passed {
						out[item.Case] = true
					}
				}
			}
		}
	}
	return out
}

func (r *multiRun) checkEach() error {
	for _, cid := range r.uncached {
		kVars := r.caseVars(cid)
		kVars["oracle_out"] = r.oraclePaths[cid]
		kOut, kErr, err := r.runStep(r.spec.CheckCmd, kVars)
		if n := parseCheckHotPathAllocs(kOut); n != nil {
			r.hotPathAllocsMap[cid] = n
		}
		if r.fatal(err) {
			return err
		}
		if err != nil {
			diag := stepDiag(kErr, kOut, err)
			r.reject(cid, classifyCheckErrorStage(diag), diag)
		}
	}
	return nil
}

// sanitize is the optional compute-sanitizer / memory-safety gate per uncached passing case.
func (r *multiRun) sanitize() error {
	if len(r.spec.SanitizerCmd) == 0 {
		return nil
	}
	for _, cid := range r.uncached {
		if !r.correctMap[cid] {
			continue
		}
		sVars := r.caseVars(cid)
		sVars["oracle_out"] = r.oraclePaths[cid]
		sOut, sErr, err := r.runStep(r.spec.SanitizerCmd, sVars)
		if r.fatal(err) {
			return err
		}
		r.sanitizerErrMap[cid] = stepDiag(sErr, sOut, err)
		ok := err == nil
		r.sanitizerPassedMap[cid] = &ok
		if !ok {
			r.correctMap[cid] = false
			r.stageMap[cid] = "sanitizer"
		}
	}
	return nil
}

func (r *multiRun) guardThreads(threadsBefore int) {
	if !r.spec.EnforceThreadGuard || threadsBefore <= 0 {
		return
	}
	if _, leaked, reason := CheckThreadCountGuard(threadsBefore); leaked {
		for _, cid := range r.cases {
			if r.correctMap[cid] {
				r.reject(cid, "thread_guard", strings.TrimSpace(r.checkErrMap[cid]+"\n"+reason))
			}
		}
	}
}

func (r *multiRun) writeStamps() {
	if r.hasCheckGate() && !r.batchCheckFailed {
		for _, cid := range r.uncached {
			if r.correctMap[cid] {
				writeCheckStamp(r.checkStamps[cid])
			}
		}
	}
}
