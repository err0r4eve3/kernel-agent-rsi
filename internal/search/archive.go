package search

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
)

// Strategy selects the candidate parent-selection topology.
type Strategy string

const (
	StrategyHillClimb  Strategy = "hillclimb"
	StrategyBeam       Strategy = "beam"
	StrategyMCTS       Strategy = "mcts"
	StrategyMAPElites  Strategy = "map-elites"
	StrategyEvo        Strategy = "evo"
	StrategySingleTree Strategy = "single-tree"
)

// Candidate represents one node in the search lineage / evolutionary archive.
type Candidate struct {
	ID              string          `json:"id"`
	ParentID        string          `json:"parent_id,omitempty"`
	Family          string          `json:"family,omitempty"`
	Bottleneck      string          `json:"bottleneck,omitempty"`
	EpisodeID       string          `json:"episode_id,omitempty"`
	SourcePath      string          `json:"source_path"`
	SourceHash      string          `json:"source_hash"`
	Verdict         string          `json:"verdict"`
	SpeedupPct      float64         `json:"speedup_pct"` // mean latency reduction % vs root (higher is better)
	ParentDeltaPct  float64         `json:"parent_delta_pct,omitempty"`
	CaseLatenciesUs map[int]float64 `json:"case_latencies_us,omitempty"`
	CaseVerdicts    map[int]string  `json:"case_verdicts,omitempty"`
	FeatureX        int             `json:"feature_x"` // e.g. code-size / register bin
	FeatureY        int             `json:"feature_y"` // e.g. memory/compute intensity bin
	Island          int             `json:"island"`
	Visits          int             `json:"visits"`
	TotalValue      float64         `json:"total_value"`
	Valid           bool            `json:"valid"`
	AnomalyAudit    bool            `json:"anomaly_audit,omitempty"`
	LibEffPct       float64         `json:"lib_eff_pct,omitempty"`
	RooflineRho     float64         `json:"roofline_rho,omitempty"`
	RegsPerThread   int             `json:"regs_per_thread,omitempty"`
	SMemBytes       int             `json:"smem_bytes,omitempty"`
	HasExplicitRefs bool            `json:"-"`
	// Confirmed is set by the post-loop champion re-test (nil = not re-tested).
	Confirmed      *bool    `json:"confirmed,omitempty"`
	ConfirmGainPct *float64 `json:"confirm_gain_pct,omitempty"`
	ConfirmReason  string   `json:"confirm_reason,omitempty"`
	// StaleSource says why the source file no longer holds the measured code (set on resume).
	StaleSource string `json:"stale_source,omitempty"`
	// Non-monotonic staging metadata (inspired by K-Search multi-step structural refactors).
	Staged           bool   `json:"staged,omitempty"`
	StagingTTL       int    `json:"staging_ttl,omitempty"`
	StagingRemaining int    `json:"staging_remaining,omitempty"`
	StagingReason    string `json:"staging_reason,omitempty"`
	ResourceImproved bool   `json:"resource_improved,omitempty"`
}

func hashContent(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

// Archive maintains candidate lineages, dedup hashes, beam frontier, MCTS stats,
// and MAP-Elites multi-island populations with periodic migration.
type Archive struct {
	Strategy          Strategy
	BeamWidth         int
	NumIslands        int
	MigrationInterval int
	ExploreC          float64

	// ControlHash is the SHA-256 of the control source that every gain here is relative to.
	ControlHash string
	// RunSeq counts the RunOptimize calls that shared this archive; it keeps candidate IDs unique.
	RunSeq int

	All         []*Candidate
	PerCaseBest map[int]*Candidate
	byID        map[string]*Candidate
	seenHash    map[string]bool
	islands     []map[string]*Candidate // per-island MAP-Elites grid keyed by "x:y"
	step        int
}

func NewArchive(strategy Strategy, beamWidth, numIslands, migrationInterval int) *Archive {
	if strategy == "" {
		strategy = StrategyMAPElites
	}
	if beamWidth <= 0 {
		beamWidth = 3
	}
	if numIslands <= 0 {
		numIslands = 2
	}
	if migrationInterval <= 0 {
		migrationInterval = 4
	}
	islands := make([]map[string]*Candidate, numIslands)
	for i := range islands {
		islands[i] = make(map[string]*Candidate)
	}
	return &Archive{
		Strategy:          strategy,
		BeamWidth:         beamWidth,
		NumIslands:        numIslands,
		MigrationInterval: migrationInterval,
		ExploreC:          1.414,
		PerCaseBest:       make(map[int]*Candidate),
		byID:              make(map[string]*Candidate),
		seenHash:          make(map[string]bool),
		islands:           islands,
	}
}

// Seen reports whether identical source content was already evaluated.
func (a *Archive) Seen(sourceContent string) bool {
	return a.seenHash[hashContent(sourceContent)]
}

// Record adds a candidate to the archive, updates lineage MCTS value, MAP-Elites cell,
// and triggers periodic cross-island elite migration. It returns false and changes nothing when
// the ID is empty or already taken: a second node with the same ID would corrupt the lineage.
func (a *Archive) Record(c Candidate, sourceContent string) bool {
	if _, taken := a.byID[c.ID]; taken || c.ID == "" {
		return false
	}
	if c.SourceHash == "" && sourceContent != "" {
		c.SourceHash = hashContent(sourceContent)
	}
	if c.SourceHash != "" {
		a.seenHash[c.SourceHash] = true
	}
	cp := c
	if cp.Visits == 0 {
		cp.Visits = 1
	}
	if cp.Valid {
		val := cp.SpeedupPct
		if cp.ParentID != "" && cp.ParentID != "root" {
			val = cp.ParentDeltaPct
		}
		if val > 0 {
			cp.TotalValue = val
		}
	}
	node := &cp
	a.All = append(a.All, node)
	a.byID[node.ID] = node

	// Backpropagate MCTS statistics along ancestor chain using marginal parent delta.
	// State files written before IDs were unique across runs can hold a cycle, so every ancestor is visited at most once.
	curID := node.ParentID
	val := node.SpeedupPct
	if node.ParentID != "" && node.ParentID != "root" {
		val = node.ParentDeltaPct
	}
	visited := map[string]bool{node.ID: true}
	for curID != "" && !visited[curID] {
		visited[curID] = true
		parent, ok := a.byID[curID]
		if !ok {
			break
		}
		parent.Visits++
		if node.Valid && val > 0 {
			parent.TotalValue += val
		}
		curID = parent.ParentID
	}

	a.placeInGrid(node)
	a.updateSpecialists(node)

	a.step++
	if a.Strategy == StrategyMAPElites && a.NumIslands > 1 && a.step%a.MigrationInterval == 0 {
		a.Migrate()
	}
	return true
}

// placeInGrid updates the island MAP-Elites cell of a valid node.
func (a *Archive) placeInGrid(node *Candidate) {
	if !node.Valid {
		return
	}
	isl := node.Island % a.NumIslands
	if isl < 0 {
		isl = 0
	}
	cell := fmt.Sprintf("%d:%d", node.FeatureX, node.FeatureY)
	prev, ok := a.islands[isl][cell]
	if !ok || node.SpeedupPct > prev.SpeedupPct {
		a.islands[isl][cell] = node
	}
}

// updateSpecialists updates the per-case best even for mixed-effects candidates (only GAIN/CONTROL_ONLY
// shapes with valid latency). Demoted and stale candidates never qualify, and neither does a kernel that
// is wrong on any case.
func (a *Archive) updateSpecialists(node *Candidate) {
	if a.PerCaseBest == nil {
		a.PerCaseBest = make(map[int]*Candidate)
	}
	if node.StaleSource != "" || (node.Confirmed != nil && !*node.Confirmed) {
		return
	}
	for _, v := range node.CaseVerdicts {
		if v == "INCORRECT" {
			return
		}
	}
	for cid, lat := range node.CaseLatenciesUs {
		if lat <= 0 {
			continue
		}
		if v, hasV := node.CaseVerdicts[cid]; hasV {
			if v == "INCORRECT" || v == "CHECK_MEASUREMENT" {
				continue
			}
			// Do not replace a specialist with an unverified regression; allow root/CONTROL_ONLY or GAIN.
			if v != "GAIN" && v != "CONTROL_ONLY" && !node.Valid {
				continue
			}
		} else if !node.Valid {
			continue
		}
		prev, ok := a.PerCaseBest[cid]
		if !ok || prev == nil {
			a.PerCaseBest[cid] = node
			continue
		}
		if prevLat, pok := prev.CaseLatenciesUs[cid]; !pok || lat < prevLat {
			a.PerCaseBest[cid] = node
		}
	}
}

// rebuildDerived recomputes the island grids and the per-case bests after a candidate lost its place.
func (a *Archive) rebuildDerived() {
	for i := range a.islands {
		a.islands[i] = make(map[string]*Candidate)
	}
	a.PerCaseBest = make(map[int]*Candidate)
	for _, c := range a.All {
		a.placeInGrid(c)
		a.updateSpecialists(c)
	}
}

// dropStaleSources invalidates candidates whose source file no longer matches the recorded hash, and
// returns how many valid ones it dropped. It calls keep for every file that still holds the measured
// code. A file that cannot be read may come back, so its candidate stays as it is; missing lists the
// errors of those that a search could still build on.
func (a *Archive) dropStaleSources(keep func(source string)) (dropped int, missing []string) {
	specialist := make(map[*Candidate]bool, len(a.PerCaseBest))
	for _, c := range a.PerCaseBest {
		specialist[c] = true
	}
	for _, c := range a.All {
		if c.ID == "root" || c.SourceHash == "" || c.StaleSource != "" {
			continue
		}
		b, err := os.ReadFile(c.SourcePath)
		if err != nil {
			if c.Valid || c.Staged || specialist[c] {
				missing = append(missing, err.Error())
			}
			continue
		}
		if abs, aerr := filepath.Abs(c.SourcePath); aerr == nil {
			c.SourcePath = abs
		}
		if hashContent(string(b)) == c.SourceHash {
			keep(string(b))
			continue
		}
		c.StaleSource = "source file was changed after the measurement"
		if c.Valid {
			dropped++
		}
		c.Valid = false
		c.Staged = false
		c.StagingRemaining = 0
		delete(a.seenHash, c.SourceHash) // the code may be proposed and measured again
	}
	a.rebuildDerived()
	return dropped, missing
}

// Migrate copies each island's overall elite candidate to the next island ring neighbor.
func (a *Archive) Migrate() int {
	migrated := 0
	for i := 0; i < a.NumIslands; i++ {
		var best *Candidate
		for _, c := range a.islands[i] {
			if best == nil || c.SpeedupPct > best.SpeedupPct {
				best = c
			}
		}
		if best == nil {
			continue
		}
		dst := (i + 1) % a.NumIslands
		cell := fmt.Sprintf("%d:%d", best.FeatureX, best.FeatureY)
		prev, ok := a.islands[dst][cell]
		if !ok || best.SpeedupPct > prev.SpeedupPct {
			a.islands[dst][cell] = best
			migrated++
		}
	}
	return migrated
}

// RebuildPerCaseBest recomputes PerCaseBest from currently valid/GAIN candidates (for example,
// after a champion fails confirmation and is marked invalid).
func (a *Archive) RebuildPerCaseBest() {
	a.PerCaseBest = make(map[int]*Candidate)
	for _, node := range a.All {
		if node == nil || !node.Valid {
			continue
		}
		for cid, lat := range node.CaseLatenciesUs {
			if lat <= 0 {
				continue
			}
			if v, hasV := node.CaseVerdicts[cid]; hasV && (v == "INCORRECT" || v == "CHECK_MEASUREMENT" || v == "NOISY") {
				continue
			}
			prev, ok := a.PerCaseBest[cid]
			if !ok || prev == nil {
				a.PerCaseBest[cid] = node
				continue
			}
			if prevLat, pok := prev.CaseLatenciesUs[cid]; !pok || lat < prevLat {
				a.PerCaseBest[cid] = node
			}
		}
	}
}

// Best returns the highest-speedup valid candidate seen so far.
func (a *Archive) Best() *Candidate {
	var best *Candidate
	for _, c := range a.All {
		if !c.Valid {
			continue
		}
		if best == nil || c.SpeedupPct > best.SpeedupPct {
			best = c
		}
	}
	return best
}

// confirmedGainPct is the gain of the fresh re-test. The in-loop gain is the maximum of many noisy
// estimates, so it must not rank candidates that have a re-test.
func (c *Candidate) confirmedGainPct() float64 {
	if c.ConfirmGainPct != nil {
		return *c.ConfirmGainPct
	}
	return c.SpeedupPct
}

// BestConfirmed returns the candidate with the highest gain in the fresh re-test, or the root.
func (a *Archive) BestConfirmed() *Candidate {
	var best *Candidate
	for _, c := range a.All {
		if !c.Valid || c.Confirmed == nil || !*c.Confirmed || c.confirmedGainPct() <= 0 {
			continue
		}
		if best == nil || c.confirmedGainPct() > best.confirmedGainPct() {
			best = c
		}
	}
	if best == nil {
		best = a.byID["root"]
	}
	return best
}

// BestFallbackForConfirm returns the highest-speedup non-root candidate that either:
//   - had NOISY/INCONCLUSIVE jitter on some cases (>= 5% gain, >= 1 GAIN case, no bad/regression cases), or
//   - beat root overall (REGRESSION_VS_PARENT with > 0% gain, >= 1 GAIN case, no bad/regression/noisy cases),
//
// so confirmChampion can re-test it under strict fresh-process 8-proc isolation after demoting a higher candidate.
func (a *Archive) BestFallbackForConfirm() *Candidate {
	var best *Candidate
	for _, c := range a.All {
		if c == nil || c.ID == "root" || c.Confirmed != nil {
			continue
		}
		isNoisyRescue := (c.Verdict == "NOISY" || c.Verdict == "INCONCLUSIVE") && c.SpeedupPct >= 5.0
		isRunnerUp := c.Verdict == "REGRESSION_VS_PARENT" && c.SpeedupPct > 0
		if !isNoisyRescue && !isRunnerUp {
			continue
		}
		hasGain, hasBad := false, false
		for _, cv := range c.CaseVerdicts {
			switch cv {
			case "GAIN":
				hasGain = true
			case "INCORRECT", "CHECK_MEASUREMENT", "REGRESSION":
				hasBad = true
			case "NOISY":
				if isRunnerUp {
					hasBad = true
				}
			}
		}
		if !hasGain || hasBad {
			continue
		}
		if best == nil || c.SpeedupPct > best.SpeedupPct {
			best = c
		}
	}
	return best
}

// hasPositiveNonRoot reports whether any valid non-root candidate achieved positive speedup.
func (a *Archive) hasPositiveNonRoot() bool {
	for _, c := range a.All {
		if c != nil && c.Valid && c.ID != "root" && c.SpeedupPct > 0 {
			return true
		}
	}
	return false
}

// BeamFrontier returns the top BeamWidth valid candidates sorted by speedup descending.
func (a *Archive) BeamFrontier() []*Candidate {
	skipRoot := a.hasPositiveNonRoot()
	var valid []*Candidate
	for _, c := range a.All {
		if !c.Valid || (skipRoot && c.ID == "root") {
			continue
		}
		valid = append(valid, c)
	}
	sort.Slice(valid, func(i, j int) bool {
		if valid[i].SpeedupPct != valid[j].SpeedupPct {
			return valid[i].SpeedupPct > valid[j].SpeedupPct
		}
		return valid[i].ID < valid[j].ID
	})
	if len(valid) > a.BeamWidth {
		valid = valid[:a.BeamWidth]
	}
	return valid
}

// SelectParent chooses the next parent to mutate according to Strategy and iteration index.
func (a *Archive) SelectParent(iter int) *Candidate {
	skipRoot := a.hasPositiveNonRoot()
	switch a.Strategy {
	case StrategyHillClimb:
		return a.Best()
	case StrategyBeam:
		frontier := a.BeamFrontier()
		if len(frontier) == 0 {
			return nil
		}
		return frontier[iter%len(frontier)]
	case StrategyMCTS:
		totalVisits := 1
		for _, c := range a.All {
			if c.Valid && !(skipRoot && c.ID == "root") {
				totalVisits += c.Visits
			}
		}
		logN := math.Log(float64(totalVisits))
		var best *Candidate
		bestUCB := math.Inf(-1)
		for _, c := range a.All {
			if !c.Valid || (skipRoot && c.ID == "root") {
				continue
			}
			v := float64(c.Visits)
			if v <= 0 {
				v = 1
			}
			mean := c.TotalValue / v
			ucb := mean + a.ExploreC*math.Sqrt(logN/v)
			if ucb > bestUCB {
				bestUCB = ucb
				best = c
			}
		}
		return best
	case StrategySingleTree:
		if !skipRoot {
			return a.Best()
		}
		best := a.Best()
		if best == nil {
			return nil
		}
		if best.ID != "root" && best.SpeedupPct > 0 && best.Visits <= 2 {
			return best
		}
		minFloor := 0.0
		if best.SpeedupPct > 0 {
			minFloor = 0.70 * best.SpeedupPct
		}
		var eligible []*Candidate
		for _, c := range a.All {
			if c != nil && c.Valid && c.ID != "root" && c.SpeedupPct >= minFloor {
				eligible = append(eligible, c)
			}
		}
		if len(eligible) == 0 {
			for _, c := range a.All {
				if c != nil && c.Valid && c.ID != "root" {
					eligible = append(eligible, c)
				}
			}
		}
		if len(eligible) == 0 {
			return best
		}
		sort.Slice(eligible, func(i, j int) bool {
			if eligible[i].Visits != eligible[j].Visits {
				return eligible[i].Visits < eligible[j].Visits
			}
			if eligible[i].SpeedupPct != eligible[j].SpeedupPct {
				return eligible[i].SpeedupPct > eligible[j].SpeedupPct
			}
			return eligible[i].ID < eligible[j].ID
		})
		return eligible[0]
	case StrategyMAPElites:
		isl := iter % a.NumIslands
		grid := a.islands[isl]
		if skipRoot {
			sortElites := func(list []*Candidate) {
				sort.Slice(list, func(i, j int) bool {
					if list[i].SpeedupPct != list[j].SpeedupPct {
						return list[i].SpeedupPct > list[j].SpeedupPct
					}
					return list[i].ID < list[j].ID
				})
			}
			var elites []*Candidate
			seen := make(map[string]bool)
			for _, c := range grid {
				if c != nil && c.Valid && c.ID != "root" && c.SpeedupPct > 0 && !seen[c.ID] {
					seen[c.ID] = true
					elites = append(elites, c)
				}
			}
			sortElites(elites)
			globalBest := a.Best()
			minFloor := 0.0
			if globalBest != nil {
				minFloor = 0.70 * globalBest.SpeedupPct
			}
			if len(elites) == 0 || (globalBest != nil && elites[0].SpeedupPct < minFloor) {
				elites = nil
				seen = make(map[string]bool)
				for _, g := range a.islands {
					for _, c := range g {
						if c != nil && c.Valid && c.ID != "root" && c.SpeedupPct > 0 && c.SpeedupPct >= minFloor && !seen[c.ID] {
							seen[c.ID] = true
							elites = append(elites, c)
						}
					}
				}
				sortElites(elites)
			} else if globalBest != nil {
				filtered := elites[:0]
				for _, c := range elites {
					if c.SpeedupPct >= minFloor {
						filtered = append(filtered, c)
					}
				}
				if len(filtered) > 0 {
					elites = filtered
				}
			}
			if len(elites) > 0 {
				topK := maxInt(a.BeamWidth, 2)
				if len(elites) > topK {
					elites = elites[:topK]
				}
				return elites[iter%len(elites)]
			}
		}
		if len(grid) == 0 {
			return a.Best()
		}
		keys := make([]string, 0, len(grid))
		for k := range grid {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		return grid[keys[iter%len(keys)]]
	default:
		return a.Best()
	}
}

// GridSize returns total occupied niche cells across all islands.
func (a *Archive) GridSize() int {
	total := 0
	for _, g := range a.islands {
		total += len(g)
	}
	return total
}

// StageCandidate marks an evaluated candidate as a non-monotonic refactor staging state
// that remains eligible as parent for ttl subsequent steps even without immediate speedup.
func (a *Archive) StageCandidate(id string, ttl int, reason string, resourceImproved bool) bool {
	if ttl <= 0 {
		return false
	}
	c, ok := a.byID[id]
	if !ok || c == nil {
		return false
	}
	c.Staged = true
	c.StagingTTL = ttl
	c.StagingRemaining = ttl
	c.StagingReason = reason
	c.ResourceImproved = resourceImproved
	return true
}

// PeekActiveStaged returns the most recent staged candidate with remaining TTL > 0.
func (a *Archive) PeekActiveStaged() *Candidate {
	for i := len(a.All) - 1; i >= 0; i-- {
		c := a.All[i]
		if c != nil && c.Staged && c.StagingRemaining > 0 {
			return c
		}
	}
	return nil
}

// ReleaseStaged gives back one staging turn that was reserved but never evaluated.
func (a *Archive) ReleaseStaged(id string) {
	if c := a.byID[id]; c != nil && c.Staged && c.StagingRemaining < c.StagingTTL {
		c.StagingRemaining++
	}
}

// PopActiveStaged returns the most recent active staged candidate and decrements its remaining TTL.
func (a *Archive) PopActiveStaged() *Candidate {
	c := a.PeekActiveStaged()
	if c == nil {
		return nil
	}
	c.StagingRemaining--
	return c
}

// PromoteStagedParent clears remaining staging TTL on parentID when a child achieves positive gain.
func (a *Archive) PromoteStagedParent(parentID string) bool {
	c, ok := a.byID[parentID]
	if !ok || c == nil || !c.Staged {
		return false
	}
	wasStaged := c.Staged
	c.StagingRemaining = 0
	c.Staged = false
	return wasStaged
}

// PruneExpiredStaged clears expired staged flags and returns how many were pruned.
func (a *Archive) PruneExpiredStaged() int {
	pruned := 0
	for _, c := range a.All {
		if c != nil && c.Staged && c.StagingRemaining <= 0 {
			c.Staged = false
			c.StagingRemaining = 0
			pruned++
		}
	}
	return pruned
}

type persistedArchive struct {
	Strategy          Strategy       `json:"strategy"`
	BeamWidth         int            `json:"beam_width"`
	NumIslands        int            `json:"num_islands"`
	MigrationInterval int            `json:"migration_interval"`
	ExploreC          float64        `json:"explore_c"`
	Step              int            `json:"step"`
	ControlHash       string         `json:"control_hash,omitempty"`
	RunSeq            int            `json:"run_seq,omitempty"`
	All               []*Candidate   `json:"all"`
	PerCaseBestIDs    map[int]string `json:"per_case_best_ids,omitempty"`
}

// Save atomically persists the archive (including lineage & per-case specialists) for resume.
func (a *Archive) Save(path string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	bestIDs := make(map[int]string, len(a.PerCaseBest))
	for cid, c := range a.PerCaseBest {
		if c != nil {
			bestIDs[cid] = c.ID
		}
	}
	doc := persistedArchive{
		Strategy:          a.Strategy,
		BeamWidth:         a.BeamWidth,
		NumIslands:        a.NumIslands,
		MigrationInterval: a.MigrationInterval,
		ExploreC:          a.ExploreC,
		Step:              a.step,
		ControlHash:       a.ControlHash,
		RunSeq:            a.RunSeq,
		All:               a.All,
		PerCaseBestIDs:    bestIDs,
	}
	b, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(b, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// LoadArchive restores a previously saved archive and rebuilds lookup maps and island grids.
func LoadArchive(path string) (*Archive, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var doc persistedArchive
	if err := json.Unmarshal(b, &doc); err != nil {
		return nil, err
	}
	a := NewArchive(doc.Strategy, doc.BeamWidth, doc.NumIslands, doc.MigrationInterval)
	if doc.ExploreC > 0 {
		a.ExploreC = doc.ExploreC
	}
	a.step = doc.Step
	a.ControlHash = doc.ControlHash
	a.RunSeq = doc.RunSeq
	for _, c := range doc.All {
		if c == nil {
			continue
		}
		a.All = append(a.All, c)
		a.byID[c.ID] = c
		if c.SourceHash != "" && c.StaleSource == "" {
			a.seenHash[c.SourceHash] = true
		}
		a.placeInGrid(c)
	}
	for cid, id := range doc.PerCaseBestIDs {
		if c, ok := a.byID[id]; ok {
			a.PerCaseBest[cid] = c
		}
	}
	return a, nil
}
