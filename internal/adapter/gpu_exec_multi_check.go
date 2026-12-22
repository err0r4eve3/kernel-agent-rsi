package adapter

import (
	"os"
	"strconv"
	"strings"
)

// prepareChecks locates pass stamps and seeds the per-case verdict maps.
func (r *multiRun) prepareChecks() {
	binaryID := binaryIdentity(r.srcSHA, r.nativeSig)
	r.checkStamps = map[int]string{}
	r.checkCachedMap = map[int]bool{}
	r.oraclePaths = map[int]string{}
	for _, cid := range r.cases {
		cSeed := *r.seed + cid
		stamp, oracle := checkStampPaths(r.workCache, checkStampKey(binaryID, cid, *r.mode, cSeed, r.harnessSHA, r.spec.CheckCmd, r.spec.SanitizerCmd))
		r.checkStamps[cid] = stamp
		r.oraclePaths[cid] = oracle
		cached := false
		if !r.spec.RecheckEveryMeasure && r.hasCheckGate() {
			if _, serr := os.Stat(stamp); serr == nil {
				cached = true
			}
		}
		r.checkCachedMap[cid] = cached
		if !cached {
			r.uncached = append(r.uncached, cid)
		}
	}
	r.correctMap = map[int]bool{}
	r.checkErrMap = map[int]string{}
	r.sanitizerPassedMap = map[int]*bool{}
	r.sanitizerErrMap = map[int]string{}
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

// check verifies uncached cases (one check_multi_cmd subprocess if configured).
func (r *multiRun) check() {
	if len(r.uncached) > 0 && len(r.spec.CheckMultiCmd) > 0 {
		uParts := make([]string, len(r.uncached))
		for i, c := range r.uncached {
			uParts[i] = strconv.Itoa(c)
		}
		kVars := cloneVars(r.baseVars)
		kVars["cases"] = strings.Join(uParts, ",")
		kOut, kErr, err := r.runStep(r.spec.CheckMultiCmd, kVars)
		if err != nil {
			diag := boundDiag(append(append([]byte{}, kErr...), kOut...))
			for _, cid := range r.uncached {
				r.correctMap[cid] = false
				r.checkErrMap[cid] = diag
			}
		}
	} else if len(r.uncached) > 0 && len(r.spec.CheckCmd) > 0 {
		for _, cid := range r.uncached {
			kVars := r.caseVars(cid)
			kVars["oracle_out"] = r.oraclePaths[cid]
			kOut, kErr, err := r.runStep(r.spec.CheckCmd, kVars)
			if err != nil {
				r.correctMap[cid] = false
				r.checkErrMap[cid] = boundDiag(append(append([]byte{}, kErr...), kOut...))
			}
		}
	}
}

// sanitize is the optional compute-sanitizer / memory-safety gate per uncached passing case.
func (r *multiRun) sanitize() {
	if len(r.uncached) > 0 && len(r.spec.SanitizerCmd) > 0 {
		for _, cid := range r.uncached {
			if !r.correctMap[cid] {
				continue
			}
			sVars := r.caseVars(cid)
			sVars["oracle_out"] = r.oraclePaths[cid]
			sOut, sErr, err := r.runStep(r.spec.SanitizerCmd, sVars)
			r.sanitizerErrMap[cid] = stderrThenStdout(sErr, sOut)
			ok := (err == nil)
			r.sanitizerPassedMap[cid] = &ok
			if !ok {
				r.correctMap[cid] = false
			}
		}
	}
}

func (r *multiRun) writeStamps() {
	if r.hasCheckGate() {
		for _, cid := range r.uncached {
			if r.correctMap[cid] {
				writeCheckStamp(r.checkStamps[cid])
			}
		}
	}
}
