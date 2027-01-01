package datarsi

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// corpusTables are the tables of each partition.
var corpusTables = []string{CorpusRunsFile, CorpusStepsFile, CorpusMeasurementsFile}

func blobRelPathForSHA(sha, ext string) string {
	sha = strings.ToLower(strings.TrimSpace(sha))
	if len(sha) < 4 {
		return ""
	}
	if ext != "" && !strings.HasPrefix(ext, ".") {
		ext = "." + ext
	}
	return filepath.ToSlash(filepath.Join("blobs", "sha256", sha[:2], sha+ext))
}

// LoadCorpusCatalog reads CATALOG.json from datasetDir.
func LoadCorpusCatalog(datasetDir string) (CorpusCatalog, error) {
	var cat CorpusCatalog
	b, err := os.ReadFile(filepath.Join(datasetDir, CorpusCatalogFile))
	if err != nil {
		return cat, err
	}
	if err := json.Unmarshal(b, &cat); err != nil {
		return cat, fmt.Errorf("decode %s: %w", CorpusCatalogFile, err)
	}
	return cat, nil
}

// readCorpusPartitions returns every row, also those of invalid runs.
func readCorpusPartitions[T any](datasetDir, visibility, file string, read func(path string) ([]T, error)) ([]T, error) {
	var all []T
	for _, vis := range resolveVisibilities(visibility) {
		rows, err := read(filepath.Join(datasetDir, vis, file))
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
		all = append(all, rows...)
	}
	return all, nil
}

// checkPartitions refuses a dataset in which a partition has some of its tables and lacks others. A complete write
// leaves all of them, even empty ones, so the folder is a partial copy or what a stopped first write left. Whoever
// reads the missing table as an empty one and writes the dataset again drops the rows for good.
func checkPartitions(datasetDir string) error {
	for _, vis := range resolveVisibilities("all") {
		var missing []string
		for _, table := range corpusTables {
			if _, err := os.Stat(filepath.Join(datasetDir, vis, table)); errors.Is(err, os.ErrNotExist) {
				missing = append(missing, vis+"/"+table)
			} else if err != nil {
				return err
			}
		}
		if len(missing) > 0 && len(missing) < len(corpusTables) {
			return fmt.Errorf("the dataset %s lacks %s: restore what is missing, or remove its %s folder if a first harvest was stopped there",
				datasetDir, strings.Join(missing, " and "), vis)
		}
	}
	return nil
}

// ReadCorpusRuns reads runs.jsonl from datasetDir for visibility ("public", "private", or "all"/""). Like the other
// readers it leaves out the rows that are marked invalid.
func ReadCorpusRuns(datasetDir, visibility string) ([]CorpusRun, error) {
	all, err := readCorpusPartitions(datasetDir, visibility, CorpusRunsFile, proc.ReadJSONL[CorpusRun])
	if err != nil {
		return nil, err
	}
	all = slices.DeleteFunc(all, func(r CorpusRun) bool { return r.Invalid != "" })
	sort.Slice(all, func(i, j int) bool { return all[i].RunID < all[j].RunID })
	return all, nil
}

// ReadCorpusSteps reads steps.jsonl from datasetDir for visibility ("public", "private", or "all"/"").
func ReadCorpusSteps(datasetDir, visibility string) ([]CorpusStep, error) {
	all, err := readCorpusPartitions(datasetDir, visibility, CorpusStepsFile, proc.ReadJSONL[CorpusStep])
	if err != nil {
		return nil, err
	}
	all = slices.DeleteFunc(all, func(st CorpusStep) bool { return st.Invalid != "" })
	slices.SortFunc(all, compareSteps)
	return all, nil
}

func compareSteps(a, b CorpusStep) int {
	return cmp.Or(cmp.Compare(a.RunID, b.RunID), cmp.Compare(a.Seq, b.Seq), cmp.Compare(a.StepID, b.StepID))
}

// ReadCorpusMeasurements reads measurements.jsonl from datasetDir for visibility ("public", "private", or "all"/"").
func ReadCorpusMeasurements(datasetDir, visibility string) ([]CorpusMeasurement, error) {
	all, err := readCorpusPartitions(datasetDir, visibility, CorpusMeasurementsFile, proc.ReadJSONL[CorpusMeasurement])
	if err != nil {
		return nil, err
	}
	all = slices.DeleteFunc(all, func(m CorpusMeasurement) bool { return m.Invalid != "" })
	sort.Slice(all, func(i, j int) bool { return all[i].MeasID < all[j].MeasID })
	return all, nil
}

// ReadCorpusBlob loads and SHA-256-verifies a content-addressed source blob inside datasetDir/<visibility>/.
func ReadCorpusBlob(datasetDir, visibility, blobRelPath, expectedSHA string) ([]byte, error) {
	if strings.TrimSpace(blobRelPath) == "" {
		return nil, fmt.Errorf("empty blob_rel_path")
	}
	cleanRel := filepath.Clean(filepath.FromSlash(blobRelPath))
	if strings.HasPrefix(cleanRel, "..") || filepath.IsAbs(cleanRel) {
		return nil, fmt.Errorf("unsafe blob_rel_path %q", blobRelPath)
	}
	full := filepath.Join(datasetDir, visibility, cleanRel)
	data, err := os.ReadFile(full)
	if err != nil {
		return nil, err
	}
	if want := strings.ToLower(strings.TrimSpace(expectedSHA)); want != "" {
		if got := sha256HexBytes(data); got != want {
			return nil, fmt.Errorf("blob %s sha256=%s, want %s", full, got, want)
		}
	}
	return data, nil
}

func resolveVisibilities(visibility string) []string {
	switch strings.ToLower(strings.TrimSpace(visibility)) {
	case VisibilityPublic:
		return []string{VisibilityPublic}
	case VisibilityPrivate:
		return []string{VisibilityPrivate}
	default:
		return []string{VisibilityPublic, VisibilityPrivate}
	}
}

// VerifyCorpusIntegrity checks a dataset against its CATALOG.json: zero unparsed errors, the SHA-256 digest of each
// table in both partitions, and what VerifyCorpusRows checks.
func VerifyCorpusIntegrity(datasetDir string) error {
	cat, err := LoadCorpusCatalog(datasetDir)
	if err != nil {
		return err
	}
	if cat.Schema != CorpusSchemaV1 {
		return fmt.Errorf("unexpected catalog schema %q (want %q)", cat.Schema, CorpusSchemaV1)
	}
	if len(cat.UnparsedErrors) > 0 {
		return fmt.Errorf("catalog records %d unparsed_errors (first: %s)", len(cat.UnparsedErrors), cat.UnparsedErrors[0])
	}
	requiredTables := []string{
		VisibilityPublic + "/" + CorpusRunsFile,
		VisibilityPublic + "/" + CorpusStepsFile,
		VisibilityPublic + "/" + CorpusMeasurementsFile,
		VisibilityPrivate + "/" + CorpusRunsFile,
		VisibilityPrivate + "/" + CorpusStepsFile,
		VisibilityPrivate + "/" + CorpusMeasurementsFile,
	}
	for _, rel := range requiredTables {
		if strings.TrimSpace(cat.TableChecksums[rel]) == "" {
			return fmt.Errorf("catalog missing checksum for required table %s", rel)
		}
	}
	tableKeys := make([]string, 0, len(cat.TableChecksums))
	for rel := range cat.TableChecksums {
		tableKeys = append(tableKeys, rel)
	}
	sort.Strings(tableKeys)
	for _, rel := range tableKeys {
		wantSHA := cat.TableChecksums[rel]
		b, rerr := os.ReadFile(filepath.Join(datasetDir, filepath.FromSlash(rel)))
		if rerr != nil {
			return fmt.Errorf("missing table %s: %w", rel, rerr)
		}
		if got := sha256HexBytes(b); got != wantSHA {
			return fmt.Errorf("table %s checksum=%s, catalog=%s", rel, got, wantSHA)
		}
	}
	return VerifyCorpusRows(datasetDir, cat)
}

// VerifyCorpusRows checks the row counts of a catalog and what the rows show without one: each ID is unique, each
// source is there with the SHA-256 that its step gives, and no public row has a host path, a token or a restricted run.
func VerifyCorpusRows(datasetDir string, cat CorpusCatalog) error {
	for _, table := range corpusTables {
		rel := VisibilityPublic + "/" + table
		b, err := os.ReadFile(filepath.Join(datasetDir, filepath.FromSlash(rel)))
		if err != nil {
			return fmt.Errorf("missing table %s: %w", rel, err)
		}
		s := string(b)
		if m := reAbsHomePath.FindString(s); m != "" {
			return fmt.Errorf("public table %s leaked host path %q", rel, m)
		}
		if m := reSecretToken.FindString(s); m != "" {
			return fmt.Errorf("public table %s leaked secret token %q", rel, m)
		}
		if m := reRestrictedTerm.FindString(s); m != "" {
			return fmt.Errorf("public table %s leaked restricted hardware term %q", rel, m)
		}
	}
	pubRuns, err := readCorpusPartitions(datasetDir, VisibilityPublic, CorpusRunsFile, proc.ReadJSONL[CorpusRun])
	if err != nil {
		return err
	}
	privRuns, err := readCorpusPartitions(datasetDir, VisibilityPrivate, CorpusRunsFile, proc.ReadJSONL[CorpusRun])
	if err != nil {
		return err
	}
	if len(pubRuns) != cat.PublicRuns || len(privRuns) != cat.PrivateRuns || len(pubRuns)+len(privRuns) != cat.DedupedRuns {
		return fmt.Errorf("run count mismatch: pub=%d/%d priv=%d/%d total=%d",
			len(pubRuns), cat.PublicRuns, len(privRuns), cat.PrivateRuns, cat.DedupedRuns)
	}
	for _, r := range pubRuns {
		if classifyVisibility(r.ArchTag, r.MachineID, r.OperatorID, r.ProvenanceSources...) == VisibilityPrivate {
			return fmt.Errorf("restricted run %q leaked into public partition (arch=%s op=%s)", r.RunID, r.ArchTag, r.OperatorID)
		}
	}

	pubSteps, err := readCorpusPartitions(datasetDir, VisibilityPublic, CorpusStepsFile, proc.ReadJSONL[CorpusStep])
	if err != nil {
		return err
	}
	privSteps, err := readCorpusPartitions(datasetDir, VisibilityPrivate, CorpusStepsFile, proc.ReadJSONL[CorpusStep])
	if err != nil {
		return err
	}
	if len(pubSteps) != cat.PublicSteps || len(privSteps) != cat.PrivateSteps || len(pubSteps)+len(privSteps) != cat.TotalSteps {
		return fmt.Errorf("step count mismatch: pub=%d/%d priv=%d/%d total=%d",
			len(pubSteps), cat.PublicSteps, len(privSteps), cat.PrivateSteps, cat.TotalSteps)
	}
	checkedBlobs := make(map[string]bool)
	for _, st := range append(append([]CorpusStep(nil), pubSteps...), privSteps...) {
		if st.BlobRelPath != "" {
			key := st.Visibility + ":" + st.BlobRelPath
			if !checkedBlobs[key] {
				if _, berr := ReadCorpusBlob(datasetDir, st.Visibility, st.BlobRelPath, st.SourceSHA256); berr != nil {
					return berr
				}
				checkedBlobs[key] = true
			}
		}
		if st.ParentBlobRelPath != "" {
			key := st.Visibility + ":" + st.ParentBlobRelPath
			if !checkedBlobs[key] {
				if _, berr := ReadCorpusBlob(datasetDir, st.Visibility, st.ParentBlobRelPath, st.ParentSHA256); berr != nil {
					return berr
				}
				checkedBlobs[key] = true
			}
		}
	}

	pubMeas, err := readCorpusPartitions(datasetDir, VisibilityPublic, CorpusMeasurementsFile, proc.ReadJSONL[CorpusMeasurement])
	if err != nil {
		return err
	}
	privMeas, err := readCorpusPartitions(datasetDir, VisibilityPrivate, CorpusMeasurementsFile, proc.ReadJSONL[CorpusMeasurement])
	if err != nil {
		return err
	}
	if len(pubMeas) != cat.PublicMeasurements || len(privMeas) != cat.PrivateMeasurements || len(pubMeas)+len(privMeas) != cat.TotalMeasurements {
		return fmt.Errorf("measurement count mismatch: pub=%d/%d priv=%d/%d total=%d",
			len(pubMeas), cat.PublicMeasurements, len(privMeas), cat.PrivateMeasurements, cat.TotalMeasurements)
	}
	return errors.Join(
		uniqueIDs("run", func(r CorpusRun) string { return r.RunID }, pubRuns, privRuns),
		uniqueIDs("step", func(st CorpusStep) string { return st.StepID }, pubSteps, privSteps),
		uniqueIDs("measurement", func(m CorpusMeasurement) string { return m.MeasID }, pubMeas, privMeas),
		checkContract(append(pubRuns, privRuns...), append(pubSteps, privSteps...), append(pubMeas, privMeas...)),
	)
}

func uniqueIDs[T any](kind string, id func(T) string, parts ...[]T) error {
	seen := map[string]bool{}
	for _, part := range parts {
		for _, row := range part {
			if seen[id(row)] {
				return fmt.Errorf("two %s rows have the ID %q", kind, id(row))
			}
			seen[id(row)] = true
		}
	}
	return nil
}
