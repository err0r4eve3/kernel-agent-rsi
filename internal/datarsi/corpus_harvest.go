package datarsi

import (
	"archive/tar"
	"archive/zip"
	"cmp"
	"compress/gzip"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

type casBlob struct {
	sha  string
	ext  string
	data []byte
}

type runBundle struct {
	run          CorpusRun
	steps        []CorpusStep
	fromSQLite   bool
	dbInlineSrcs int
}

type corpusCollector struct {
	wsRoot      string
	datasetAbs  string
	blobs       map[string]casBlob
	fileToSHA   map[string]string // normalized path suffix or basename -> sha256
	telemetry   map[string]runTelemetry
	runs        map[string]*runBundle
	meas        map[string]CorpusMeasurement
	extRefs     map[string]*ExternalRefIndex
	unparsed    []string
	unknownJSON map[string]int  // folder -> .json files with no known record layout
	copies      []string        // tables of other datasets
	copiedRuns  map[string]bool // public IDs of the runs in those tables
	preloaded   map[string]bool // IDs of the runs that the dataset already holds
	namedByPath map[string]bool // public IDs that fileRunID gave
	filesSeen   int
	tarsSeen    int
	sqlitesSeen int
}

type runTelemetry struct {
	model           string
	thinkingMode    string
	totalTokens     int
	reasoningTokens int
}

func newCorpusCollector(wsRoot, datasetAbs string) *corpusCollector {
	return &corpusCollector{
		wsRoot:     wsRoot,
		datasetAbs: datasetAbs,
		blobs:      make(map[string]casBlob),
		fileToSHA:  make(map[string]string),
		telemetry:  make(map[string]runTelemetry),
		runs:       make(map[string]*runBundle),
		meas:       make(map[string]CorpusMeasurement),
		extRefs:    make(map[string]*ExternalRefIndex),

		unknownJSON: make(map[string]int),
		copiedRuns:  make(map[string]bool),
		preloaded:   make(map[string]bool),
		namedByPath: make(map[string]bool),
	}
}

func (c *corpusCollector) addSourceBytes(originPath, ext string, raw []byte) {
	if len(raw) == 0 || len(raw) > 8*1024*1024 {
		return
	}
	if ext == "" {
		ext = strings.ToLower(filepath.Ext(originPath))
	}
	if ext == "" {
		ext = ".txt"
	}
	sha := sha256HexBytes(raw)
	if _, exists := c.blobs[sha]; !exists {
		cp := make([]byte, len(raw))
		copy(cp, raw)
		c.blobs[sha] = casBlob{sha: sha, ext: ext, data: cp}
	}
	slashed := filepath.ToSlash(originPath)
	base := filepath.Base(slashed)
	// If filename itself is a 64-hex sha256, index that too.
	stem := strings.TrimSuffix(base, filepath.Ext(base))
	if len(stem) == 64 && proc.IsHex(stem) && strings.EqualFold(stem, sha) {
		c.fileToSHA[strings.ToLower(stem)] = sha
	}
	c.fileToSHA[slashed] = sha
	parentBase := filepath.Base(filepath.Dir(slashed)) + "/" + base
	if _, ok := c.fileToSHA[parentBase]; !ok {
		c.fileToSHA[parentBase] = sha
	}
	if _, ok := c.fileToSHA["base:"+base]; !ok {
		c.fileToSHA["base:"+base] = sha
	}
}

func (c *corpusCollector) lookupBlob(sha string) (casBlob, bool) {
	sha = strings.ToLower(strings.TrimSpace(sha))
	if len(sha) != 64 {
		return casBlob{}, false
	}
	b, ok := c.blobs[sha]
	return b, ok
}

func (c *corpusCollector) resolveCandidateFileSHA(contextPath, fileName string) string {
	fileName = strings.TrimSpace(fileName)
	if fileName == "" {
		return ""
	}
	slashedCtx := filepath.ToSlash(contextPath)
	dir := filepath.ToSlash(filepath.Dir(slashedCtx))
	candidates := []string{
		dir + "/" + fileName,
		filepath.ToSlash(filepath.Dir(dir)) + "/" + fileName,
		filepath.ToSlash(filepath.Dir(filepath.Dir(dir))) + "/candidates/" + fileName,
		filepath.Base(dir) + "/" + filepath.Base(fileName),
		"base:" + filepath.Base(fileName),
	}
	for _, k := range candidates {
		if sha, ok := c.fileToSHA[k]; ok {
			return sha
		}
	}
	return ""
}

// HarvestCorpus performs a read-only multi-pass harvest across ScanRoots (files + tar/zip archives),
// backfills content-addressed kernel sources, deduplicates runs/steps/measurements, splits public vs private
// partitions, and writes CATALOG.json atomically under DatasetDir.
func HarvestCorpus(ctx context.Context, opts HarvestOptions) (CorpusCatalog, error) {
	wsRoot := strings.TrimSpace(opts.WorkspaceRoot)
	if wsRoot == "" {
		cwd, err := os.Getwd()
		if err != nil {
			return CorpusCatalog{}, err
		}
		wsRoot = cwd
	}
	wsAbs, err := filepath.Abs(wsRoot)
	if err != nil {
		return CorpusCatalog{}, err
	}
	datasetDir := strings.TrimSpace(opts.DatasetDir)
	if datasetDir == "" {
		datasetDir = store.DatasetDir(opts.RuntimeRoot)
	}
	datasetAbs, err := filepath.Abs(datasetDir)
	if err != nil {
		return CorpusCatalog{}, err
	}
	roots := opts.ScanRoots
	if len(roots) == 0 {
		runtimeRoot := store.ResolveRoot(opts.RuntimeRoot)
		if !filepath.IsAbs(runtimeRoot) {
			runtimeRoot = filepath.Join(wsAbs, runtimeRoot)
		}
		for _, full := range []string{runtimeRoot, filepath.Join(wsAbs, "scratch"), filepath.Join(wsAbs, "docs")} {
			if _, serr := os.Stat(full); serr == nil {
				roots = append(roots, full)
			}
		}
	}

	if err := os.MkdirAll(datasetAbs, 0o755); err != nil {
		return CorpusCatalog{}, err
	}
	unlock, err := LockDataset(ctx, datasetAbs)
	if err != nil {
		return CorpusCatalog{}, err
	}
	defer unlock()

	col := newCorpusCollector(wsAbs, datasetAbs)
	if _, err := col.preloadExistingDataset(); err != nil {
		return CorpusCatalog{}, err
	}
	var cleanRoots []string
	for _, r := range roots {
		absR, aerr := filepath.Abs(r)
		if aerr != nil {
			continue
		}
		if _, serr := os.Stat(absR); serr != nil {
			continue
		}
		cleanRoots = append(cleanRoots, sanitizePublicPath(wsAbs, absR))
	}

	// Pass 1: Pre-index all kernel sources (.py/.cu/.hip/.c) and meter/gateway telemetry logs across disk & archives.
	for _, r := range roots {
		if ctx.Err() != nil {
			return CorpusCatalog{}, ctx.Err()
		}
		if err := col.walkRoot(ctx, r, 1); err != nil {
			return CorpusCatalog{}, err
		}
	}
	// Pass 2: Extract all 5 families of experiment records and reconcile against CAS blobs + telemetry.
	for _, r := range roots {
		if ctx.Err() != nil {
			return CorpusCatalog{}, ctx.Err()
		}
		if err := col.walkRoot(ctx, r, 2); err != nil {
			return CorpusCatalog{}, err
		}
	}

	return col.finalizeAndWrite(cleanRoots)
}

// preloadExistingDataset reads what the dataset already holds. The tables decide that. The catalog is an index of them,
// which a copy of the public repository lacks, and adds only facts about earlier scans, such as their file counts.
func (c *corpusCollector) preloadExistingDataset() ([]string, error) {
	prevCat, lerr := LoadCorpusCatalog(c.datasetAbs)
	if lerr != nil && !errors.Is(lerr, fs.ErrNotExist) {
		return nil, fmt.Errorf("load existing dataset catalog: %w", lerr)
	}
	if err := checkPartitions(c.datasetAbs); err != nil {
		return nil, err
	}
	c.filesSeen = prevCat.TotalFilesInspected
	c.tarsSeen = prevCat.TarArchivesInspected
	c.sqlitesSeen = prevCat.SQLiteDBsInspected
	for _, ref := range prevCat.ExternalReferences {
		rc := ref
		c.extRefs[rc.Name] = &rc
	}
	existingRuns, rerr := readCorpusPartitions(c.datasetAbs, "all", CorpusRunsFile, proc.ReadAllOfJSONL[CorpusRun])
	if rerr != nil {
		return nil, fmt.Errorf("read existing dataset runs: %w", rerr)
	}
	existingSteps, sterr := readCorpusPartitions(c.datasetAbs, "all", CorpusStepsFile, proc.ReadAllOfJSONL[CorpusStep])
	if sterr != nil {
		return nil, fmt.Errorf("read existing dataset steps: %w", sterr)
	}
	existingMeas, merr := readCorpusPartitions(c.datasetAbs, "all", CorpusMeasurementsFile, proc.ReadAllOfJSONL[CorpusMeasurement])
	if merr != nil {
		return nil, fmt.Errorf("read existing dataset measurements: %w", merr)
	}
	slices.SortFunc(existingSteps, compareSteps)
	stepsByRun := make(map[string][]CorpusStep)
	for _, st := range existingSteps {
		origVis := st.Visibility
		if st.BlobRelPath != "" {
			if raw, berr := ReadCorpusBlob(c.datasetAbs, origVis, st.BlobRelPath, st.SourceSHA256); berr == nil {
				c.addSourceBytes(st.BlobRelPath, st.SourceExt, raw)
			}
		}
		if st.ParentBlobRelPath != "" {
			if raw, berr := ReadCorpusBlob(c.datasetAbs, origVis, st.ParentBlobRelPath, st.ParentSHA256); berr == nil {
				c.addSourceBytes(st.ParentBlobRelPath, st.SourceExt, raw)
			}
		}
		st.Visibility = ""
		st.OperatorID = inferOperatorName(st.OperatorID, st.RunID)
		stepsByRun[st.RunID] = append(stepsByRun[st.RunID], st)
	}
	restrictedMeasRuns := make(map[string]bool)
	for _, m := range existingMeas {
		cleanMach := rePxAlias.ReplaceAllString(m.MachineID, "metax-n260")
		if classifyVisibility(m.ArchTag, cleanMach, m.OperatorID, m.SourceFile) == VisibilityPrivate || valueHasRestrictedContent(m.Metrics) {
			restrictedMeasRuns[m.RunID] = true
		}
	}
	renamedRunID := make(map[string]string)
	for _, r := range existingRuns {
		oldID := r.RunID
		r.MachineID = rePxAlias.ReplaceAllString(r.MachineID, "metax-n260")
		if restrictedMeasRuns[oldID] {
			r.Visibility = VisibilityPrivate
		} else if r.Visibility != VisibilityPrivate || isLegacyPromotableHardwareRun(r, oldID) {
			r.Visibility = ""
		}
		if r.Visibility == "" && r.RunID == "kb-evidence-registry-private" && classifyVisibility(r.ArchTag, r.MachineID, "kb_evidence_multi_op", r.ProvenanceSources...) == VisibilityPublic {
			r.RunID = "kb-evidence-registry"
			r.OperatorID = "kb_evidence_multi_op"
			renamedRunID[oldID] = r.RunID
		} else {
			r.OperatorID = inferOperatorName(r.OperatorID, r.RunID)
			if r.Visibility == "" && strings.HasSuffix(r.RunID, "-private") && classifyVisibility(r.ArchTag, r.MachineID, r.OperatorID, r.ProvenanceSources...) == VisibilityPublic {
				r.RunID = strings.TrimSuffix(r.RunID, "-private")
				renamedRunID[oldID] = r.RunID
			}
		}
		steps := stepsByRun[oldID]
		if newID, ok := renamedRunID[oldID]; ok {
			for i := range steps {
				steps[i].RunID = newID
			}
		}
		inlineCnt := 0
		if r.HasDBInlineSources {
			inlineCnt = 1
		}
		if prev, exists := c.runs[r.RunID]; exists {
			prev.run.MeasurementCount += r.MeasurementCount
			for _, p := range r.ProvenanceSources {
				if !slices.Contains(prev.run.ProvenanceSources, p) {
					prev.run.ProvenanceSources = append(prev.run.ProvenanceSources, p)
				}
			}
			prev.steps = append(prev.steps, steps...)
			continue
		}
		c.preloaded[r.RunID] = true
		c.runs[r.RunID] = &runBundle{
			run:          r,
			steps:        steps,
			fromSQLite:   r.BaselineSHA256 != "", // only a ledger names the baseline
			dbInlineSrcs: inlineCnt,
		}
	}
	for _, m := range existingMeas {
		m.MachineID = rePxAlias.ReplaceAllString(m.MachineID, "metax-n260")
		if m.Visibility == VisibilityPrivate {
			if _, promoted := renamedRunID[m.RunID]; (promoted || verify.InferBackendFromArch(m.ArchTag) == "maca") && !restrictedMeasRuns[m.RunID] {
				if !verify.IsRestrictedArch(m.ArchTag) && !valueHasRestrictedContent(m.Metrics) {
					m.Visibility = VisibilityPublic
				}
			}
		} else {
			m.Visibility = VisibilityPublic
		}
		if m.RunID != "kb-evidence-registry-private" && m.RunID != "kb-evidence-registry" {
			m.OperatorID = inferOperatorName(m.OperatorID, m.RunID)
		}
		if newID, ok := renamedRunID[m.RunID]; ok {
			oldPrefix := m.RunID + ":"
			m.RunID = newID
			if strings.HasPrefix(m.MeasID, oldPrefix) {
				m.MeasID = newID + ":" + strings.TrimPrefix(m.MeasID, oldPrefix)
			}
		}
		c.meas[m.MeasID] = m
	}
	return prevCat.ScannedRoots, nil
}

func isLegacyPromotableHardwareRun(r CorpusRun, oldID string) bool {
	if verify.IsRestrictedArch(r.ArchTag) || verify.IsRestrictedArch(r.MachineID) || verify.IsRestrictedArch(oldID) || verify.IsRestrictedArch(r.Conclusion) {
		return false
	}
	if oldID == "kb-evidence-registry-private" || verify.InferBackendFromArch(r.ArchTag) == "maca" {
		return true
	}
	low := strings.ToLower(r.ArchTag + " " + r.MachineID + " " + oldID)
	for _, kw := range []string{"xcore", "n260", "c500", "c550", "c600", "maca", "metax"} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

// LockDataset keeps writers out of the dataset in dir. A writer replaces the tables one by one and the catalog last,
// so a reader that checks the tables against the catalog needs the lock too.
func LockDataset(ctx context.Context, dir string) (unlock func(), err error) {
	return proc.LockFile(ctx, filepath.Join(dir, ".dataset.lock"))
}

// ArchiveCampaignToDataset incrementally archives or updates a single closed campaign into datasetDir.
// It acquires the cross-process dataset file lock so parallel workers finishing campaigns never race.
func ArchiveCampaignToDataset(ctx context.Context, db *store.DB, campaignID, campaignDir, datasetDir, archHint string) error {
	if db == nil || strings.TrimSpace(campaignID) == "" {
		return fmt.Errorf("ArchiveCampaignToDataset: db and campaignID are required")
	}
	if strings.TrimSpace(datasetDir) == "" {
		datasetDir = store.DatasetDir("")
	}
	datasetAbs, err := filepath.Abs(datasetDir)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(datasetAbs, 0o755); err != nil {
		return err
	}
	unlock, err := LockDataset(ctx, datasetAbs)
	if err != nil {
		return err
	}
	defer unlock()

	wsAbs, _ := os.Getwd()
	col := newCorpusCollector(wsAbs, datasetAbs)
	prevRoots, err := col.preloadExistingDataset()
	if err != nil {
		return err
	}
	if len(prevRoots) == 0 {
		prevRoots = []string{sanitizePublicPath(wsAbs, datasetAbs)}
	}

	// Index local campaignDir sources and gateway logs before extracting the campaign row.
	if strings.TrimSpace(campaignDir) != "" {
		_ = filepath.WalkDir(campaignDir, func(p string, d fs.DirEntry, werr error) error {
			if werr != nil || d.IsDir() {
				col.miss(p, "walk", werr)
				return nil
			}
			ext := strings.ToLower(filepath.Ext(d.Name()))
			if verify.IsKernelSourceExt(ext) || filepath.Base(filepath.Dir(p)) == "sources" {
				raw, rerr := os.ReadFile(p)
				if rerr != nil {
					col.miss(p, "read", rerr)
					return nil
				}
				col.addSourceBytes(p, ext, raw)
			} else if strings.HasSuffix(d.Name(), ".jsonl") && strings.Contains(d.Name(), "gateway_audit") {
				raw, rerr := os.ReadFile(p)
				if rerr != nil {
					col.miss(p, "read", rerr)
					return nil
				}
				col.ingestTelemetryJSONL(raw)
			}
			return nil
		})
	}

	origin := store.CampaignsDBFile
	if strings.TrimSpace(campaignDir) != "" {
		origin = store.CampaignsDBPath(campaignDir)
	}
	campaign, err := col.readCampaign(ctx, db, campaignID, campaignDir, origin, archHint)
	if err != nil {
		return err
	}
	delete(col.runs, PublicID(campaign.run.RunID)) // the ledger holds the newest state
	col.upsertRunBundle(campaign)

	_, err = col.finalizeAndWrite(prevRoots)
	return err
}

func (c *corpusCollector) classifyExternalRef(slashed string) string {
	for _, marker := range []struct {
		sub  string
		name string
	}{
		{"/raw/MAGOS/", "MAGOS"},
		{"/raw/nemo-gym/", "nemo-gym"},
		{"/raw/RSI-Efficiency/", "RSI-Efficiency"},
		{"/colab-mcp-repo/", "colab-mcp-repo"},
	} {
		if idx := strings.Index(slashed, marker.sub); idx >= 0 {
			if ref, ok := c.extRefs[marker.name]; ok {
				ref.FileCount++
			} else {
				rel := sanitizePublicPath(c.wsRoot, slashed[:idx+len(marker.sub)-1])
				c.extRefs[marker.name] = &ExternalRefIndex{Name: marker.name, RelPath: rel, FileCount: 1}
			}
			return marker.name
		}
	}
	return ""
}

func shouldSkipWalkDir(slashed, rootSlashed, base, datasetAbs string) bool {
	if filepath.Clean(slashed) == filepath.Clean(datasetAbs) {
		return true
	}
	if slashed == rootSlashed {
		return false
	}
	switch base {
	case ".git", "node_modules", ".venv", "__pycache__", "target", "bin", "dist", "cache", "staging":
		return true
	}
	// Skip embedded full repo worktree clones and codex agent $HOME state sandboxes inside the scanned root,
	// without matching ancestor segments of absRoot itself (e.g. /home/<user>/...).
	rel := strings.TrimPrefix(slashed, strings.TrimSuffix(rootSlashed, "/"))
	for _, sub := range []string{"/home/", "/tree/", "/src_pre5l/", "/ab-tree/"} {
		if strings.Contains(rel+"/", sub) {
			return true
		}
	}
	return false
}

// miss records an input that the dataset does not hold, or holds in part. A harvest without such records is what
// allows the local originals to be deleted, so nothing may be skipped silently. A file that is gone is no loss.
func (c *corpusCollector) miss(path, what string, err error) {
	if err == nil || errors.Is(err, fs.ErrNotExist) {
		return
	}
	c.unparsed = append(c.unparsed, fmt.Sprintf("%s: %s: %v", sanitizePublicPath(c.wsRoot, path), what, err))
}

// skipUnknown counts a .json file that the dataset leaves out because no reader knows its layout.
func (c *corpusCollector) skipUnknown(path string) {
	folder := filepath.Dir(path)
	if rel, err := filepath.Rel(c.wsRoot, folder); err == nil && filepath.IsLocal(rel) {
		parts := strings.Split(filepath.ToSlash(rel), "/")
		folder = strings.Join(parts[:min(2, len(parts))], "/")
	}
	c.unknownJSON[folder]++
}

// skipDatasetCopy tells whether rows are a table of a harvested dataset, wherever that table lies. Such a table
// repeats experiments that have their own originals, so reading it as an experiment counts them twice.
func (c *corpusCollector) skipDatasetCopy(path string, rows []map[string]any) bool {
	if s := rows[0]["schema"]; s != CorpusSchemaV1 && s != BenchSuiteSchemaV1 {
		return false
	}
	c.copies = append(c.copies, sanitizePublicPath(c.wsRoot, path))
	for _, row := range rows {
		if id := asString(row["run_id"]); id != "" {
			c.copiedRuns[PublicID(id)] = true
		}
	}
	return true
}

var reDeclaredAA = regexp.MustCompile(`(?i)^\s*A/A\b`)

// declaresAAControl tells whether every submission of a run says that it is an A/A control, that is, the same code
// against itself. A confirmation has no hypothesis of its own.
func declaresAAControl(steps []CorpusStep) bool {
	declared := false
	for _, st := range steps {
		if st.Purpose == store.PurposeConfirm {
			continue
		}
		if !reDeclaredAA.MatchString(st.Hypothesis) {
			return false
		}
		declared = true
	}
	return declared
}

func tooLarge(size, limit int64) error {
	return fmt.Errorf("%d bytes are more than the limit of %d", size, limit)
}

const maxSourceBytes = 8 * 1024 * 1024

// readUpTo reads a file, or fails when it has more than limit bytes.
func readUpTo(path string, limit int64) ([]byte, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if fi.Size() > limit {
		return nil, tooLarge(fi.Size(), limit)
	}
	return os.ReadFile(path)
}

func (c *corpusCollector) walkRoot(ctx context.Context, root string, pass int) error {
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return err
	}
	info, err := os.Stat(absRoot)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	if !info.IsDir() {
		return c.handleFile(ctx, absRoot, pass)
	}
	rootSlashed := filepath.ToSlash(absRoot)
	return filepath.WalkDir(absRoot, func(p string, d fs.DirEntry, werr error) error {
		if werr != nil {
			if pass == 2 {
				c.miss(p, "walk", werr)
			}
			return nil
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		slashed := filepath.ToSlash(p)
		if d.IsDir() {
			if shouldSkipWalkDir(slashed, rootSlashed, d.Name(), c.datasetAbs) {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasPrefix(d.Name(), "._") || d.Name() == ".DS_Store" {
			return nil
		}
		if pass == 1 {
			if c.classifyExternalRef(slashed) != "" {
				return nil
			}
			c.filesSeen++
		} else {
			for _, sub := range []string{"/raw/MAGOS/", "/raw/nemo-gym/", "/raw/RSI-Efficiency/", "/colab-mcp-repo/"} {
				if strings.Contains(slashed, sub) {
					return nil
				}
			}
		}
		return c.handleFile(ctx, p, pass)
	})
}

func (c *corpusCollector) handleFile(ctx context.Context, path string, pass int) error {
	base := filepath.Base(path)
	lowBase := strings.ToLower(base)
	ext := strings.ToLower(filepath.Ext(base))
	slashed := filepath.ToSlash(path)

	if strings.HasSuffix(lowBase, ".tar.gz") || strings.HasSuffix(lowBase, ".tgz") || ext == ".tar" {
		// Skip compiled release binary tarballs.
		if strings.HasPrefix(lowBase, "kernel-agent-rsi-") || strings.Contains(lowBase, "bin_update") || strings.Contains(lowBase, "go_bins") || strings.Contains(lowBase, "vram_fix") || strings.Contains(lowBase, "wave3_engine") {
			return nil
		}
		return c.scanTarArchive(ctx, path, pass)
	}
	if ext == ".zip" {
		if strings.Contains(lowBase, "kernels") {
			return c.scanZipArchive(path, pass)
		}
		return nil
	}

	if pass == 1 {
		if verify.IsKernelSourceExt(ext) || filepath.Base(filepath.Dir(slashed)) == "sources" {
			raw, err := readUpTo(path, maxSourceBytes)
			if err != nil {
				c.miss(path, "read", err)
				return nil
			}
			c.addSourceBytes(path, ext, raw)
			return nil
		}
		if ext == ".jsonl" && (strings.Contains(lowBase, "meter") || strings.Contains(lowBase, "gateway_audit")) {
			raw, err := os.ReadFile(path)
			if err != nil {
				c.miss(path, "read", err)
				return nil
			}
			c.ingestTelemetryJSONL(raw)
		}
		return nil
	}

	// Pass 2: Extract structured experiment records.
	if ext == ".db" || ext == ".sqlite" || ext == ".sqlite3" {
		c.sqlitesSeen++
		c.harvestSQLiteFile(ctx, path, path)
		return nil
	}
	if ext == ".jsonl" || ext == ".json" {
		raw, err := readUpTo(path, 64*1024*1024)
		if err != nil || len(raw) == 0 {
			c.miss(path, "read", err)
			return nil
		}
		if ext == ".jsonl" {
			c.harvestJSONLBytes(path, raw)
		} else {
			c.harvestJSONBytes(path, raw)
		}
	}
	return nil
}

func (c *corpusCollector) scanTarArchive(ctx context.Context, archivePath string, pass int) error {
	f, err := os.Open(archivePath)
	if err != nil {
		if pass == 2 {
			c.miss(archivePath, "open archive", err)
		}
		return nil
	}
	defer f.Close()

	if pass == 1 {
		c.tarsSeen++
	}
	var r io.Reader = f
	low := strings.ToLower(archivePath)
	if strings.HasSuffix(low, ".gz") || strings.HasSuffix(low, ".tgz") {
		gz, gerr := gzip.NewReader(f)
		if gerr != nil {
			if pass == 2 {
				c.miss(archivePath, "gunzip", gerr)
			}
			return nil
		}
		defer gz.Close()
		r = gz
	}
	tr := tar.NewReader(r)
	for {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		hdr, terr := tr.Next()
		if terr == io.EOF {
			break
		}
		if terr != nil {
			if pass == 2 {
				c.miss(archivePath, "tar stream", terr)
			}
			break
		}
		if hdr.Typeflag != tar.TypeReg || hdr.Size <= 0 {
			continue
		}
		inner := strings.TrimLeft(filepath.ToSlash(hdr.Name), "./")
		innerBase := filepath.Base(inner)
		if strings.HasPrefix(innerBase, "._") || innerBase == ".DS_Store" {
			continue
		}
		if strings.Contains("/"+inner, "/.venv/") || strings.Contains("/"+inner, "/node_modules/") || strings.Contains("/"+inner, "/home/") {
			continue
		}
		ext := strings.ToLower(filepath.Ext(innerBase))
		vpath := archivePath + "::" + inner

		lowInner := strings.ToLower(innerBase)
		isSource := verify.IsKernelSourceExt(ext) || filepath.Base(filepath.Dir(inner)) == "sources"
		isTelemetry := !isSource && ext == ".jsonl" && (strings.Contains(lowInner, "meter") || strings.Contains(lowInner, "gateway_audit"))
		isDB := ext == ".db" || ext == ".sqlite" || ext == ".sqlite3"
		limit := int64(32 * 1024 * 1024)
		switch {
		case pass == 1 && isSource:
			limit = maxSourceBytes
		case pass == 1 && isTelemetry, pass == 2 && (isDB || ext == ".jsonl" || ext == ".json"):
		default:
			continue
		}
		if hdr.Size > limit {
			c.miss(vpath, "read", tooLarge(hdr.Size, limit))
			continue
		}
		raw, rerr := io.ReadAll(tr)
		if rerr != nil {
			c.miss(vpath, "read", rerr)
			continue
		}
		switch {
		case pass == 1 && isSource:
			c.addSourceBytes(vpath, ext, raw)
		case pass == 1:
			c.ingestTelemetryJSONL(raw)
		case isDB:
			c.harvestArchivedSQLite(ctx, vpath, ext, raw)
		case ext == ".jsonl":
			c.harvestJSONLBytes(vpath, raw)
		default:
			c.harvestJSONBytes(vpath, raw)
		}
	}
	return nil
}

// harvestArchivedSQLite reads a ledger that is a member of an archive through a temporary file.
func (c *corpusCollector) harvestArchivedSQLite(ctx context.Context, vpath, ext string, raw []byte) {
	tmp, err := os.CreateTemp("", "karsi-tar-db-*"+ext)
	if err != nil {
		c.miss(vpath, "extract", err)
		return
	}
	defer os.Remove(tmp.Name())
	_, err = tmp.Write(raw)
	if err = errors.Join(err, tmp.Close()); err != nil {
		c.miss(vpath, "extract", err)
		return
	}
	c.sqlitesSeen++
	c.harvestSQLiteFile(ctx, tmp.Name(), vpath)
}

func (c *corpusCollector) scanZipArchive(archivePath string, pass int) error {
	if pass != 1 {
		return nil
	}
	zr, err := zip.OpenReader(archivePath)
	if err != nil {
		c.miss(archivePath, "open zip", err)
		return nil
	}
	defer zr.Close()
	c.tarsSeen++
	for _, zf := range zr.File {
		if zf.FileInfo().IsDir() || zf.UncompressedSize64 == 0 {
			continue
		}
		base := filepath.Base(zf.Name)
		if strings.HasPrefix(base, "._") {
			continue
		}
		ext := strings.ToLower(filepath.Ext(base))
		if !verify.IsKernelSourceExt(ext) {
			continue
		}
		vpath := archivePath + "::" + zf.Name
		if zf.UncompressedSize64 > maxSourceBytes {
			c.miss(vpath, "read", fmt.Errorf("%d bytes are more than the limit of %d", zf.UncompressedSize64, maxSourceBytes))
			continue
		}
		rc, oerr := zf.Open()
		if oerr != nil {
			c.miss(vpath, "read", oerr)
			continue
		}
		raw, rerr := io.ReadAll(rc)
		_ = rc.Close()
		if rerr != nil {
			c.miss(vpath, "read", rerr)
			continue
		}
		c.addSourceBytes(vpath, ext, raw)
	}
	return nil
}

func sqliteTableSet(ctx context.Context, raw *sql.DB) (map[string]bool, error) {
	names, err := store.QueryStrings(ctx, raw, `SELECT name FROM sqlite_master WHERE type='table'`)
	out := make(map[string]bool, len(names))
	for _, n := range names {
		out[n] = true
	}
	return out, err
}

func sqliteColumnSet(ctx context.Context, raw *sql.DB, table string) (map[string]bool, error) {
	names, err := store.QueryStrings(ctx, raw, `SELECT name FROM pragma_table_info(?)`, table)
	cols := make(map[string]bool, len(names))
	for _, n := range names {
		cols[n] = true
	}
	return cols, err
}

func (c *corpusCollector) harvestSQLiteFile(ctx context.Context, dbDiskPath, originPath string) {
	ro, err := store.OpenReadOnly(dbDiskPath)
	if err != nil {
		c.miss(originPath, "open sqlite", err)
		return
	}
	defer ro.Close()

	tabs, err := sqliteTableSet(ctx, ro.Raw())
	if err != nil {
		c.miss(originPath, "list tables", err)
		return
	}

	hasCampaigns := false
	if tabs["campaign_contracts"] {
		cids, qerr := store.QueryStrings(ctx, ro.Raw(), `SELECT campaign_id FROM campaign_contracts ORDER BY started_at ASC, campaign_id ASC`)
		c.miss(originPath, "list campaigns", qerr)
		for _, cid := range cids {
			if strings.TrimSpace(cid) == "" {
				continue
			}
			hasCampaigns = true
			campDir := ""
			if !strings.Contains(originPath, "::") {
				candDir := filepath.Join(filepath.Dir(dbDiskPath), cid)
				if st, serr := os.Stat(candDir); serr == nil && st.IsDir() {
					campDir = candDir
				} else {
					campDir = filepath.Dir(dbDiskPath)
				}
			}
			campaign, err := c.readCampaign(ctx, ro, cid, campDir, originPath, "")
			if err != nil {
				c.miss(originPath, "campaign "+cid, err)
				continue
			}
			c.upsertRunBundle(campaign)
		}
	}

	// Standalone trajectory DB without campaign_contracts (e.g. legacy rsi.sqlite).
	if !hasCampaigns && tabs["datarsi_trajectories"] {
		trajs, terr := ListTrajectories(ctx, ro, "")
		c.miss(originPath, "trajectories", terr)
		if len(trajs) > 0 {
			c.ingestStandaloneTrajectories(trajs, originPath)
		}
	}

	// Standalone probe_events DB (e.g. probe_events.sqlite).
	if !hasCampaigns && tabs["probe_events"] {
		c.ingestProbeEventsTable(ctx, ro.Raw(), originPath)
	}
}

func (c *corpusCollector) readCampaign(ctx context.Context, db *store.DB, cid, campDir, originPath, archHint string) (*runBundle, error) {
	tabs, err := sqliteTableSet(ctx, db.Raw())
	if err != nil {
		return nil, err
	}

	// 1. Load inline campaign_sources if present.
	inlineSrcCount := 0
	if tabs["campaign_sources"] {
		srows, err := db.Raw().QueryContext(ctx, `SELECT sha256, ext, content FROM campaign_sources WHERE campaign_id = ?`, cid)
		if err != nil {
			return nil, fmt.Errorf("campaign sources: %w", err)
		}
		defer srows.Close()
		for srows.Next() {
			var sha, ext, content string
			if err := srows.Scan(&sha, &ext, &content); err != nil {
				return nil, fmt.Errorf("campaign sources: %w", err)
			}
			if content != "" {
				c.addSourceBytes(originPath+"::campaign_sources/"+sha+ext, ext, []byte(content))
				inlineSrcCount++
			}
		}
		if err := errors.Join(srows.Err(), srows.Close()); err != nil {
			return nil, fmt.Errorf("campaign sources: %w", err)
		}
	}

	// 2. Read contract metadata flexibly across schema versions.
	var cfgJSON, baseSHA, startedAt string
	if tabs["campaign_contracts"] {
		err := db.Raw().QueryRowContext(ctx,
			`SELECT config_json, baseline_sha256, started_at FROM campaign_contracts WHERE campaign_id = ?`, cid,
		).Scan(&cfgJSON, &baseSHA, &startedAt)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return nil, fmt.Errorf("campaign contract: %w", err)
		}
	}

	// 3. Read campaign state flexibly across Schema V5..V16.
	state, closedAt, champNode, opName, hwID := "unknown", "", "", "", ""
	if tabs["campaigns"] {
		cols, err := sqliteColumnSet(ctx, db.Raw(), "campaigns")
		if err != nil {
			return nil, fmt.Errorf("campaign columns: %w", err)
		}
		champCol := "''"
		if cols["champion_node_id"] {
			champCol = "COALESCE(champion_node_id, '')"
		} else if cols["champion_id"] {
			champCol = "COALESCE(champion_id, '')"
		}
		closedCol := "''"
		if cols["closed_at"] {
			closedCol = "COALESCE(closed_at, '')"
		} else if cols["updated_at"] {
			closedCol = "COALESCE(updated_at, '')"
		}
		opCol := "''"
		if cols["operator_name"] {
			opCol = "COALESCE(operator_name, '')"
		}
		hwCol := "''"
		if cols["hardware_id"] {
			hwCol = "COALESCE(hardware_id, '')"
		}
		q := fmt.Sprintf(`SELECT COALESCE(state, ''), %s, %s, %s, %s FROM campaigns WHERE id = ?`,
			closedCol, champCol, opCol, hwCol)
		err = db.Raw().QueryRowContext(ctx, q, cid).Scan(&state, &closedAt, &champNode, &opName, &hwID)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return nil, fmt.Errorf("campaign state: %w", err)
		}
	}

	archTag, opFromCfg, modelFromCfg, kbHoldout := parseCampaignConfigHints(cfgJSON)
	if archTag == "" {
		archTag = firstNonEmpty(archHint, hwID, inferArchFromPath(originPath, cid))
	}
	archTag = verify.CanonicalArchTag(archTag)
	backend := verify.InferBackendFromArch(archTag)
	operatorID := inferOperatorName(opName, opFromCfg, cid, originPath)
	machineID := inferMachineFromPath(originPath, archTag)

	subs, err := db.ListSubmissions(ctx, cid, "")
	if err != nil {
		return nil, err
	}
	runID := c.runIDOf(cid, startedAt)
	// The name of a submission starts with that of its campaign.
	nodeID := func(id string) string {
		if rest, ok := strings.CutPrefix(id, cid+"-"); ok {
			return runID + "-" + rest
		}
		return id
	}

	var steps []CorpusStep
	var totalGPUMs, totalWaitMs int64
	fullSrcSteps := 0
	bestGainPct := 0.0
	bestSpeedup := 0.0
	runVerdict := ""
	champSHA := ""
	conclusion := ""

	// Check adjacent report.json if available on disk.
	if campDir != "" {
		if rb, rerr := os.ReadFile(filepath.Join(campDir, "report.json")); rerr == nil {
			var repDoc struct {
				Conclusion string `json:"conclusion"`
				Champion   *struct {
					Verdict   string  `json:"verdict"`
					Champion  string  `json:"champion"`
					SourceSHA string  `json:"source_sha256"`
					GainPct   float64 `json:"gain_vs_baseline_pct"`
				} `json:"champion"`
			}
			if json.Unmarshal(rb, &repDoc) == nil {
				conclusion = repDoc.Conclusion
				if repDoc.Champion != nil {
					if repDoc.Champion.Verdict != "" {
						runVerdict = repDoc.Champion.Verdict
					}
					if repDoc.Champion.Champion != "" {
						champNode = repDoc.Champion.Champion
					}
					if repDoc.Champion.SourceSHA != "" {
						champSHA = repDoc.Champion.SourceSHA
					}
					if repDoc.Champion.GainPct > 0 {
						bestGainPct = repDoc.Champion.GainPct
						bestSpeedup = speedupOrZero(bestGainPct)
					}
				}
			}
		}
	}

	originRegime := classifyOriginRegime(cid, operatorID, originPath, len(subs))
	vis := classifyVisibility(archTag, machineID, operatorID, originPath)

	for _, s := range subs {
		totalGPUMs += s.GPUMillis
		totalWaitMs += s.GPULockWaitMillis

		if s.Purpose == store.PurposeConfirm {
			var conf ledgerConfirmResult
			if json.Unmarshal([]byte(s.ResultJSON), &conf) == nil && conf.Verdict != "" {
				runVerdict = conf.Verdict
				if conf.Champion != "" {
					champNode = conf.Champion
				}
				if conf.SourceSHA != "" {
					champSHA = conf.SourceSHA
				}
				if conf.GainPct > 0 {
					bestGainPct = conf.GainPct
					bestSpeedup = speedupOrZero(conf.GainPct)
				}
			}
		}

		var res struct {
			Verdict        string   `json:"verdict"`
			Accepted       bool     `json:"accepted"`
			GainPct        float64  `json:"gain_vs_baseline_pct"`
			ParentGainPct  float64  `json:"gain_vs_parent_pct"`
			GeomeanSpeedup float64  `json:"geomean_speedup"`
			WeightedSOL    float64  `json:"weighted_sol"`
			Stage          string   `json:"stage"`
			ErrorStage     string   `json:"error_stage"`
			Reason         string   `json:"reason"`
			NRegs          *int     `json:"n_regs"`
			NSpills        *int     `json:"n_spills"`
			SharedBytes    *int     `json:"shared_bytes"`
			Errors         []string `json:"errors"`
		}
		if s.ResultJSON != "" {
			c.miss(originPath, "result of "+s.ID, json.Unmarshal([]byte(s.ResultJSON), &res))
		}
		stage := firstNonEmpty(res.ErrorStage, res.Stage)
		verdict := firstNonEmpty(nameVerdict(res.Verdict, stage), strings.ToUpper(s.State))
		speedup := res.GeomeanSpeedup
		if speedup <= 0 && res.GainPct != 0 {
			speedup = speedupOrZero(res.GainPct)
		}
		if s.Purpose == "score" && res.Accepted && speedup > bestSpeedup {
			bestSpeedup = speedup
			bestGainPct = res.GainPct
			if champNode == "" {
				champNode = s.ID
				champSHA = s.SourceSHA256
			}
		}

		ext := s.SourceExt
		if ext == "" {
			ext = ".py"
		}
		var blobRel, parentBlobRel, diffHunk string
		tier := CompletenessMetrics
		if b, ok := c.lookupBlob(s.SourceSHA256); ok {
			blobRel = blobRelPathForSHA(b.sha, b.ext)
			ext = b.ext
			tier = CompletenessFull
			fullSrcSteps++
			if blobHasRestrictedOrLeakyContent(b.data) {
				vis = VisibilityPrivate
			}
			if pb, pok := c.lookupBlob(firstNonEmpty(s.ParentSHA256, baseSHA)); pok {
				parentBlobRel = blobRelPathForSHA(pb.sha, pb.ext)
				if blobHasRestrictedOrLeakyContent(pb.data) {
					vis = VisibilityPrivate
				}
				diffHunk = compactLineDiff(string(pb.data), string(b.data), 48)
			}
		} else if s.State != store.SubmissionDone {
			tier = CompletenessPartial
		}

		failClass := classifyStepFailure(verdict, stage, res.Reason, s.Reason)
		antiHack := isAntiHackVerdict(verdict, res.Reason, s.Reason)
		steps = append(steps, CorpusStep{
			Schema:             CorpusSchemaV1,
			StepID:             nodeID(s.ID),
			RunID:              runID,
			Seq:                int(s.Seq),
			ParentStepID:       nodeID(s.ParentID),
			Purpose:            s.Purpose,
			State:              s.State,
			OriginRegime:       originRegime,
			Visibility:         vis,
			CompletenessTier:   tier,
			ArchTag:            archTag,
			OperatorID:         operatorID,
			Family:             s.Family,
			Hypothesis:         s.Hypothesis,
			Verdict:            verdict,
			OriginalVerdict:    verdict,
			Accepted:           res.Accepted,
			SourceSHA256:       s.SourceSHA256,
			ParentSHA256:       firstNonEmpty(s.ParentSHA256, baseSHA),
			SourceExt:          ext,
			BlobRelPath:        blobRel,
			ParentBlobRelPath:  parentBlobRel,
			DiffHunk:           diffHunk,
			SpeedupVsBase:      speedup,
			GainVsBasePct:      res.GainPct,
			GainVsParentPct:    res.ParentGainPct,
			WeightedSOL:        res.WeightedSOL,
			NRegs:              res.NRegs,
			NSpills:            res.NSpills,
			SharedBytes:        res.SharedBytes,
			GPUMs:              s.GPUMillis,
			GPULockWaitMs:      s.GPULockWaitMillis,
			ZeroGPUT0:          s.ZeroGPUT0,
			QuotaExempt:        s.QuotaExempt,
			FailClass:          failClass,
			Failure:            firstNonEmpty(FailureReason(s.ResultJSON), clipUnredacted(s.Reason, failureReasonBytes)),
			IsAntiHackNegative: antiHack,
			CreatedAt:          s.CreatedAt,
			FinishedAt:         s.FinishedAt,
		})
	}

	if baseBlob, ok := c.lookupBlob(baseSHA); ok && blobHasRestrictedOrLeakyContent(baseBlob.data) {
		vis = VisibilityPrivate
	}

	runTier := CompletenessMetrics
	if len(subs) == 0 {
		runTier = CompletenessPartial
	} else if fullSrcSteps > 0 {
		runTier = CompletenessFull
	}
	if runVerdict == "" {
		if bestSpeedup > 1.0 {
			runVerdict = "UNCONFIRMED_GAIN"
		} else if len(subs) == 0 {
			runVerdict = "EMPTY"
		} else {
			runVerdict = strings.ToUpper(state)
		}
	}

	tel := c.lookupTelemetry(cid, operatorID)
	model := firstNonEmpty(tel.model, modelFromCfg)
	var wallSec float64
	if st, err1 := time.Parse(time.RFC3339Nano, startedAt); err1 == nil {
		if et, err2 := time.Parse(time.RFC3339Nano, closedAt); err2 == nil && et.After(st) {
			wallSec = et.Sub(st).Seconds()
		}
	}

	run := CorpusRun{
		Schema:             CorpusSchemaV1,
		RunID:              runID,
		RecordKind:         RecordKindCampaign,
		OriginRegime:       originRegime,
		Visibility:         vis,
		CompletenessTier:   runTier,
		ArchTag:            archTag,
		Backend:            backend,
		MachineID:          machineID,
		OperatorID:         operatorID,
		Model:              model,
		ThinkingMode:       tel.thinkingMode,
		State:              state,
		Verdict:            runVerdict,
		ChampionID:         nodeID(champNode),
		ChampionSHA256:     champSHA,
		BaselineSHA256:     baseSHA,
		SpeedupVsBase:      bestSpeedup,
		GainVsBasePct:      bestGainPct,
		SubmissionCount:    len(steps),
		FullSourceSteps:    fullSrcSteps,
		GPUSeconds:         float64(totalGPUMs) / 1000.0,
		GPULockWaitSeconds: float64(totalWaitMs) / 1000.0,
		WallSeconds:        wallSec,
		TotalTokens:        tel.totalTokens,
		ReasoningTokens:    tel.reasoningTokens,
		OracleVersion:      memory.CurrentOracleVersion,
		KBHoldoutSameTask:  kbHoldout,
		HasDBInlineSources: inlineSrcCount > 0,
		StartedAt:          startedAt,
		ClosedAt:           closedAt,
		Conclusion:         conclusion,
		ProvenanceSources:  []string{originPath},
	}

	return &runBundle{run: run, steps: steps, fromSQLite: true, dbInlineSrcs: inlineSrcCount}, nil
}

// runIDOf returns the run ID of campaign cid. Two ledgers can hold different campaigns of one name. The start of a
// campaign never changes, so the one that is read later gets its start behind the name, and both keep their steps.
func (c *corpusCollector) runIDOf(cid, startedAt string) string {
	for _, id := range []string{cid, PublicID(cid)} {
		if b := c.runs[id]; b != nil && b.fromSQLite && b.run.StartedAt != "" && startedAt != "" && b.run.StartedAt != startedAt {
			second, _, _ := strings.Cut(startedAt, ".")
			return cid + "-" + strings.NewReplacer("-", "", ":", "", "Z", "").Replace(second)
		}
	}
	return cid
}

// PublicID replaces the host aliases in a run, step or measurement ID.
func PublicID(id string) string {
	return rePxAlias.ReplaceAllString(reWinHomeAlias.ReplaceAllString(id, "amd-rx7900xtx"), "metax-n260")
}

// usePublicIDs renames everything to its public ID and merges what then has the same ID. A source file
// whose name holds a host alias is otherwise a second run next to its own copy in the dataset.
func (c *corpusCollector) usePublicIDs() {
	for _, id := range slices.Sorted(maps.Keys(c.runs)) {
		b := c.runs[id]
		for i := range b.steps {
			b.steps[i].RunID, b.steps[i].StepID = PublicID(b.steps[i].RunID), PublicID(b.steps[i].StepID)
		}
		if clean := PublicID(id); clean != id {
			delete(c.runs, id)
			b.run.RunID = clean
			c.upsertRunBundle(b)
		}
	}
	for _, id := range slices.Sorted(maps.Keys(c.meas)) {
		m := c.meas[id]
		clean, run := PublicID(id), PublicID(m.RunID)
		if clean == id && run == m.RunID {
			continue
		}
		delete(c.meas, id)
		m.MeasID, m.RunID = clean, run
		c.meas[clean] = m // the fresh reading replaces the copy in the dataset
	}
}

func bundleRichness(b *runBundle) int {
	score := len(b.steps)*10 + b.run.FullSourceSteps*100 + b.run.MeasurementCount
	if b.fromSQLite {
		score += 10000
	}
	if b.run.State == "closed" {
		score += 25
	}
	if b.run.Verdict == "CONFIRMED" {
		score += 25 // an aborted attempt may have left a report under the same campaign ID
	}
	return score
}

// namesForeignChampion is true when the champion of other is no submission of ledger. Two campaigns can have one name, and
// a report carries only that name, so other then tells about the second campaign. A confirmation without a champion cannot
// be placed either.
func namesForeignChampion(ledger *runBundle, other CorpusRun) bool {
	if !ledger.fromSQLite || other.ChampionID == "root" {
		return false
	}
	if other.ChampionID == "" && other.ChampionSHA256 == "" {
		return other.Verdict == "CONFIRMED"
	}
	return !slices.ContainsFunc(ledger.steps, func(st CorpusStep) bool {
		return PublicID(st.StepID) == PublicID(other.ChampionID) || other.ChampionSHA256 != "" && st.SourceSHA256 == other.ChampionSHA256
	})
}

func (c *corpusCollector) upsertRunBundle(incoming *runBundle) {
	id := strings.TrimSpace(incoming.run.RunID)
	if id == "" {
		return
	}
	existing, ok := c.runs[id]
	if !ok {
		c.runs[id] = incoming
		return
	}
	// Union provenance sources and escalate visibility to private if either copy is private.
	provs := append([]string(nil), existing.run.ProvenanceSources...)
	for _, p := range incoming.run.ProvenanceSources {
		if !slices.Contains(provs, p) {
			provs = append(provs, p)
		}
	}
	vis := VisibilityPublic
	if existing.run.Visibility == VisibilityPrivate || incoming.run.Visibility == VisibilityPrivate {
		vis = VisibilityPrivate
	}
	inlineMax := max(existing.dbInlineSrcs, incoming.dbInlineSrcs)

	// A fresh reading replaces an equally complete copy: this version may find more in the same files.
	primary, secondary := existing, incoming
	if bundleRichness(incoming) >= bundleRichness(existing) {
		primary, secondary = incoming, existing
	}
	primary.run.ProvenanceSources = provs
	primary.run.Visibility = vis
	primary.dbInlineSrcs = inlineMax
	primary.run.HasDBInlineSources = inlineMax > 0
	if primary.run.ArchTag == "" {
		primary.run.ArchTag = secondary.run.ArchTag
		primary.run.Backend = secondary.run.Backend
	}
	if primary.run.OperatorID == "" || primary.run.OperatorID == "unknown" {
		primary.run.OperatorID = secondary.run.OperatorID
	}
	if primary.run.Model == "" {
		primary.run.Model = secondary.run.Model
	}
	foreign := namesForeignChampion(primary, secondary.run)
	if primary.run.Conclusion == "" && !foreign {
		primary.run.Conclusion = secondary.run.Conclusion
	}
	primary.run.Invalid = cmp.Or(primary.run.Invalid, secondary.run.Invalid)
	// The gateway logs hold these, and the ledger of a campaign may come without them.
	primary.run.ThinkingMode = cmp.Or(primary.run.ThinkingMode, secondary.run.ThinkingMode)
	primary.run.TotalTokens = cmp.Or(primary.run.TotalTokens, secondary.run.TotalTokens)
	primary.run.ReasoningTokens = cmp.Or(primary.run.ReasoningTokens, secondary.run.ReasoningTokens)
	primary.run.GPUSeconds = cmp.Or(primary.run.GPUSeconds, secondary.run.GPUSeconds)
	primary.run.WallSeconds = cmp.Or(primary.run.WallSeconds, secondary.run.WallSeconds)
	// A confirmation that only the other copy holds comes with its own kernel and speed. It does not undo a failed one.
	confirmed := !foreign && secondary.run.Verdict == "CONFIRMED" && primary.run.Verdict != "CONFIRMED" && primary.run.Verdict != "NOT_CONFIRMED"
	if confirmed {
		primary.run.Verdict = "CONFIRMED"
		primary.run.ChampionID = cmp.Or(secondary.run.ChampionID, primary.run.ChampionID)
		primary.run.ChampionSHA256 = cmp.Or(secondary.run.ChampionSHA256, primary.run.ChampionSHA256)
	}
	if !foreign && secondary.run.SpeedupVsBase > 0 && (confirmed || primary.run.SpeedupVsBase <= 0) {
		primary.run.SpeedupVsBase = secondary.run.SpeedupVsBase
		primary.run.GainVsBasePct = secondary.run.GainVsBasePct
	}
	c.runs[id] = primary
}

// visibilityOf decides where a run goes, from the run itself, its steps and their sources. Until the tables are written,
// the field of the run can be empty.
func (c *corpusCollector) visibilityOf(b *runBundle) string {
	if b.run.Visibility == VisibilityPrivate {
		return VisibilityPrivate
	}
	for _, st := range b.steps {
		if st.Visibility == VisibilityPrivate || classifyVisibility(st.ArchTag, "", st.OperatorID) == VisibilityPrivate {
			return VisibilityPrivate
		}
		for _, sha := range []string{st.SourceSHA256, st.ParentSHA256} {
			if bl, ok := c.lookupBlob(sha); ok && blobHasRestrictedOrLeakyContent(bl.data) {
				return VisibilityPrivate
			}
		}
	}
	return classifyVisibility(b.run.ArchTag, b.run.MachineID, b.run.OperatorID, b.run.ProvenanceSources...)
}

func (c *corpusCollector) finalizeAndWrite(scannedRoots []string) (CorpusCatalog, error) {
	c.usePublicIDs()
	for _, b := range c.runs {
		for i := range b.steps {
			settleStep(&b.steps[i])
		}
	}
	c.settleMeasurements()
	c.joinCopies()
	invalidNotHeld, err := c.markInvalidRuns()
	if err != nil {
		return CorpusCatalog{}, err
	}
	cat := CorpusCatalog{
		Schema:               CorpusSchemaV1,
		GeneratedAt:          time.Now().UTC().Format(time.RFC3339),
		DatasetDir:           sanitizePublicPath(c.wsRoot, c.datasetAbs),
		ScannedRoots:         scannedRoots,
		TotalFilesInspected:  c.filesSeen,
		TarArchivesInspected: c.tarsSeen,
		SQLiteDBsInspected:   c.sqlitesSeen,
		ByRecordKind:         make(map[string]int),
		ByOriginRegime:       make(map[string]int),
		ByArchTag:            make(map[string]int),
		ByCompleteness:       make(map[string]int),
		TableChecksums:       make(map[string]string),
		UnparsedErrors:       []string{},
		UnknownJSON:          c.unknownJSON,
		DatasetCopies:        c.copies,
		InvalidRunsNotHeld:   invalidNotHeld,
	}
	if len(c.unparsed) > 0 {
		cat.UnparsedErrors = append(cat.UnparsedErrors, c.unparsed...)
		sort.Strings(cat.UnparsedErrors)
	}
	for _, ref := range c.extRefs {
		cat.ExternalReferences = append(cat.ExternalReferences, *ref)
	}
	sort.Slice(cat.ExternalReferences, func(i, j int) bool {
		return cat.ExternalReferences[i].Name < cat.ExternalReferences[j].Name
	})

	for _, id := range slices.Sorted(maps.Keys(c.copiedRuns)) {
		if c.runs[id] == nil {
			cat.RunsOnlyInCopies = append(cat.RunsOnlyInCopies, id)
		}
	}

	// Count measurements per run & propagate private visibility between runs and measurements.
	runMeasCount := make(map[string]int)
	for _, m := range c.meas {
		runMeasCount[m.RunID]++
		if b, ok := c.runs[m.RunID]; ok && m.Visibility == VisibilityPrivate {
			b.run.Visibility = VisibilityPrivate
		}
	}

	runIDs := make([]string, 0, len(c.runs))
	for id := range c.runs {
		runIDs = append(runIDs, id)
	}
	sort.Strings(runIDs)

	var pubRuns, privRuns []CorpusRun
	var pubSteps, privSteps []CorpusStep
	pubBlobs := make(map[string]casBlob)
	privBlobs := make(map[string]casBlob)

	for _, id := range runIDs {
		b := c.runs[id]
		r := b.run
		r.Schema = CorpusSchemaV1
		if r.OriginRegime == OriginAutonomousAgent && declaresAAControl(b.steps) {
			r.OriginRegime = OriginCalibrationControl
		}
		if mc := runMeasCount[id]; mc > 0 {
			r.MeasurementCount = mc
		}
		vis := c.visibilityOf(b)
		r.Visibility = vis
		b.run.Visibility = vis

		// Materialize referenced blobs into the matching partition.
		fullSteps := 0
		for i := range b.steps {
			st := &b.steps[i]
			st.Schema = CorpusSchemaV1
			st.Visibility = vis
			st.OriginRegime = r.OriginRegime
			st.Invalid = r.Invalid
			if bl, ok := c.lookupBlob(st.SourceSHA256); ok {
				st.BlobRelPath = blobRelPathForSHA(bl.sha, bl.ext)
				st.SourceExt = bl.ext
				st.CompletenessTier = CompletenessFull
				fullSteps++
				if vis == VisibilityPublic {
					pubBlobs[bl.sha] = bl
				} else {
					privBlobs[bl.sha] = bl
				}
			}
			if pbl, ok := c.lookupBlob(st.ParentSHA256); ok {
				st.ParentBlobRelPath = blobRelPathForSHA(pbl.sha, pbl.ext)
				if vis == VisibilityPublic {
					pubBlobs[pbl.sha] = pbl
				} else {
					privBlobs[pbl.sha] = pbl
				}
			}
			if vis == VisibilityPublic {
				st.OperatorID = sanitizePublicText(st.OperatorID)
				st.Hypothesis = sanitizePublicText(st.Hypothesis)
				st.DiffHunk = sanitizePublicText(st.DiffHunk)
				st.Failure = sanitizePublicText(st.Failure)
				pubSteps = append(pubSteps, *st)
			} else {
				privSteps = append(privSteps, *st)
			}
		}
		r.FullSourceSteps = fullSteps
		r.HasDBInlineSources = b.dbInlineSrcs > 0 || r.HasDBInlineSources
		if r.RecordKind == RecordKindCampaign {
			if r.HasDBInlineSources {
				cat.DBInlineSourceCampaigns++
			}
			if fullSteps > 0 {
				cat.FullSourceCampaigns++
				if !r.HasDBInlineSources {
					cat.BackfilledSourceCampaigns++
				}
			}
			if fullSteps > 0 {
				r.CompletenessTier = CompletenessFull
			}
		}

		if vis == VisibilityPublic {
			r.OperatorID = sanitizePublicText(r.OperatorID)
			cleanProvs := make([]string, 0, len(r.ProvenanceSources))
			for _, p := range r.ProvenanceSources {
				sp := sanitizePublicPath(c.wsRoot, p)
				if sp != "" && !slices.Contains(cleanProvs, sp) {
					cleanProvs = append(cleanProvs, sp)
				}
			}
			r.ProvenanceSources = cleanProvs
			r.Conclusion = sanitizePublicText(r.Conclusion)
			r.MachineID = sanitizePublicText(r.MachineID)
			sort.Strings(r.ProvenanceSources) // the clean names sort in another order
			pubRuns = append(pubRuns, r)
		} else {
			sort.Strings(r.ProvenanceSources)
			privRuns = append(privRuns, r)
		}

		if r.Invalid != "" {
			cat.InvalidRuns++
		}
		cat.ByRecordKind[r.RecordKind]++
		cat.ByOriginRegime[r.OriginRegime]++
		archKey := r.ArchTag
		if archKey == "" {
			archKey = "unspecified"
		}
		cat.ByArchTag[archKey]++
		cat.ByCompleteness[r.CompletenessTier]++
	}

	measIDs := make([]string, 0, len(c.meas))
	for id := range c.meas {
		measIDs = append(measIDs, id)
	}
	sort.Strings(measIDs)
	var pubMeas, privMeas []CorpusMeasurement
	for _, id := range measIDs {
		m := c.meas[id]
		m.Schema = CorpusSchemaV1
		vis := m.Visibility
		if vis == "" {
			vis = VisibilityPublic
		}
		if b, ok := c.runs[m.RunID]; ok {
			m.Invalid = b.run.Invalid
			if b.run.Visibility == VisibilityPrivate {
				vis = VisibilityPrivate
			}
		}
		if classifyVisibility(m.ArchTag, m.MachineID, m.OperatorID, m.SourceFile) == VisibilityPrivate || valueHasRestrictedContent(m.Metrics) {
			vis = VisibilityPrivate
		}
		m.Visibility = vis
		if vis == VisibilityPublic {
			m.OperatorID = sanitizePublicText(m.OperatorID)
			m.Protocol = sanitizePublicText(m.Protocol)
			m.SourceFile = sanitizePublicPath(c.wsRoot, m.SourceFile)
			m.MachineID = sanitizePublicText(m.MachineID)
			m.Metrics = sanitizePublicMap(c.wsRoot, m.Metrics)
			pubMeas = append(pubMeas, m)
		} else {
			privMeas = append(privMeas, m)
		}
	}

	// Write CAS blobs into public/ and private/ partitions.
	if err := writeBlobMap(filepath.Join(c.datasetAbs, VisibilityPublic), pubBlobs); err != nil {
		return cat, err
	}
	if err := writeBlobMap(filepath.Join(c.datasetAbs, VisibilityPrivate), privBlobs); err != nil {
		return cat, err
	}

	// Write JSONL tables atomically and record SHA-256 checksums.
	tables := []struct {
		rel   string
		write func(string) (string, error)
	}{
		{VisibilityPublic + "/" + CorpusRunsFile, func(p string) (string, error) { return proc.WriteJSONL(p, pubRuns) }},
		{VisibilityPublic + "/" + CorpusStepsFile, func(p string) (string, error) { return proc.WriteJSONL(p, pubSteps) }},
		{VisibilityPublic + "/" + CorpusMeasurementsFile, func(p string) (string, error) { return proc.WriteJSONL(p, pubMeas) }},
		{VisibilityPrivate + "/" + CorpusRunsFile, func(p string) (string, error) { return proc.WriteJSONL(p, privRuns) }},
		{VisibilityPrivate + "/" + CorpusStepsFile, func(p string) (string, error) { return proc.WriteJSONL(p, privSteps) }},
		{VisibilityPrivate + "/" + CorpusMeasurementsFile, func(p string) (string, error) { return proc.WriteJSONL(p, privMeas) }},
	}
	for _, tbl := range tables {
		sum, werr := tbl.write(filepath.Join(c.datasetAbs, filepath.FromSlash(tbl.rel)))
		if werr != nil {
			return cat, werr
		}
		cat.TableChecksums[tbl.rel] = sum
	}

	cat.DedupedRuns = len(pubRuns) + len(privRuns)
	cat.PublicRuns = len(pubRuns)
	cat.PrivateRuns = len(privRuns)
	cat.TotalSteps = len(pubSteps) + len(privSteps)
	cat.PublicSteps = len(pubSteps)
	cat.PrivateSteps = len(privSteps)
	cat.TotalMeasurements = len(pubMeas) + len(privMeas)
	cat.PublicMeasurements = len(pubMeas)
	cat.PrivateMeasurements = len(privMeas)
	cat.PublicSourceBlobs = len(pubBlobs)
	cat.PrivateSourceBlobs = len(privBlobs)
	cat.TotalSourceBlobs = len(pubBlobs) + len(privBlobs)

	if err := proc.WriteJSON(filepath.Join(c.datasetAbs, CorpusCatalogFile), cat, 0o644); err != nil {
		return cat, err
	}
	return cat, nil
}

func writeBlobMap(partDir string, blobs map[string]casBlob) error {
	keys := make([]string, 0, len(blobs))
	for k := range blobs {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		bl := blobs[k]
		rel := blobRelPathForSHA(bl.sha, bl.ext)
		dst := filepath.Join(partDir, filepath.FromSlash(rel))
		if st, err := os.Stat(dst); err == nil && st.Size() == int64(len(bl.data)) {
			continue
		}
		if err := proc.WriteFileAtomic(dst, bl.data, 0o644); err != nil {
			return err
		}
	}
	return nil
}
