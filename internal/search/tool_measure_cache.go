package search

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
)

func (r *optimizeRun) routeBaselineCacheContext(route measureRoute) (ctrlSHA string, seed int, timingMode string, flushBytes int64, envFP string, ok bool) {
	if r == nil || r.cacheFile == "" || r.cfg.Adapter == nil {
		return "", 0, "", 0, "", false
	}
	if len(r.ctrlRaw) > 0 {
		sum := sha256.Sum256(r.ctrlRaw)
		ctrlSHA = hex.EncodeToString(sum[:])
	} else if sha, err := adapter.SHA256File(r.cfg.ControlPath); err == nil {
		ctrlSHA = sha
	}
	if ctrlSHA == "" {
		return "", 0, "", 0, "", false
	}
	protocol, err := r.cfg.Adapter.ExecutionFingerprint()
	if err != nil {
		return "", 0, "", 0, "", false
	}
	monitor := strings.TrimSpace(r.cfg.Monitor)
	if monitor == "" {
		monitor = "noop"
	}
	envFP = monitor + ":" + strconv.Itoa(r.defaultDev) + "|" + protocol
	if route == routeResident && r.cfg.T1Resident != nil {
		envFP += "|" + strings.Join(r.cfg.T1Resident.Cmd, "\x00")
	}
	timingMode = strings.TrimSpace(r.cfg.TimingMode)
	if timingMode == "" {
		timingMode = "cold"
	}
	flushBytes = r.cfg.FlushBytes
	if flushBytes <= 0 {
		flushBytes = funnel.RecommendedFlushBytes(r.cfg.ArchSpec)
	}
	return ctrlSHA, r.cfg.EffectiveSeed(), timingMode, flushBytes, envFP, true
}

func (r *optimizeRun) loadDiskRouteBaseline(route measureRoute, cases []int) map[int]float64 {
	ctrlSHA, effSeed, timingMode, flushBytes, envFP, ok := r.routeBaselineCacheContext(route)
	if !ok || len(cases) == 0 {
		return nil
	}
	bc, err := funnel.LoadBaselineCache(r.cacheFile)
	if err != nil || bc == nil || len(bc.Entries) == 0 {
		return nil
	}
	found := make(map[int]float64, len(cases))
	for _, cid := range cases {
		key := funnel.CacheKey(ctrlSHA, cid, "public", effSeed+cid, timingMode, flushBytes, envFP)
		ent, exists := bc.Entries[key]
		if !exists || !ent.Correct || ent.MedianUs <= 0 {
			continue
		}
		found[cid] = ent.MedianUs
		if ent.ExpectedDigest != "" && len(ent.OracleControlOutput) > 0 {
			r.mu.Lock()
			if r.ctrlOracleByExpected == nil {
				r.ctrlOracleByExpected = make(map[string][]float64)
			}
			r.ctrlOracleByExpected[ent.ExpectedDigest] = ent.OracleControlOutput
			r.mu.Unlock()
		}
	}
	if len(found) == 0 {
		return nil
	}
	r.mu.Lock()
	if r.routeBaselineUs == nil {
		r.routeBaselineUs = make(map[measureRoute]map[int]float64)
	}
	if r.routeBaselineUs[route] == nil {
		r.routeBaselineUs[route] = make(map[int]float64)
	}
	for cid, us := range found {
		if r.routeBaselineUs[route][cid] <= 0 {
			r.routeBaselineUs[route][cid] = us
		}
	}
	r.mu.Unlock()
	return found
}

func (r *optimizeRun) saveDiskRouteBaseline(m caseMeasurements) {
	ctrlSHA, effSeed, timingMode, flushBytes, envFP, ok := r.routeBaselineCacheContext(m.route)
	if !ok || len(m.results) == 0 {
		return
	}
	bc, err := funnel.LoadBaselineCache(r.cacheFile)
	if err != nil || bc == nil {
		return
	}
	changed := false
	now := time.Now().UTC().Format(time.RFC3339)
	for cid, mr := range m.results {
		if !mr.Correct {
			continue
		}
		us, okUs := preferredMeasureUs(mr)
		if !okUs || mr.MedianUs == nil || *mr.MedianUs <= 0 {
			continue
		}
		key := funnel.CacheKey(ctrlSHA, cid, "public", effSeed+cid, timingMode, flushBytes, envFP)
		if existing, exists := bc.Entries[key]; exists && existing.Correct && existing.MedianUs > 0 {
			continue
		}
		compileLog := mr.PtxasRaw
		if compileLog == "" {
			compileLog = mr.CompileStderr
		}
		expDigest, ctrlOut := funnel.ExtractOracleControl(mr.OracleOutPath)
		bc.Entries[key] = funnel.BaselineEntry{
			MedianUs:            us,
			NativeSignature:     mr.NativeSignature,
			CompileLog:          compileLog,
			HotPathAllocs:       mr.HotPathAllocs,
			ExpectedDigest:      expDigest,
			OracleControlOutput: ctrlOut,
			Correct:             true,
			Timestamp:           now,
		}
		changed = true
	}
	if changed {
		if serr := bc.Save(); serr != nil {
			recordEngineRSIFailure(context.Background(), r.cfg.Store, r.cfg.CampaignID, "t1_cache:save_failed", serr)
		}
	}
}
