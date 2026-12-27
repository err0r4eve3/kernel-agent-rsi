package bench

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// SWEOutputLayout mirrors swe_kernel_bench.output_layout.OutputLayout.
type SWEOutputLayout struct {
	OutputIndex int    `json:"output_index"`
	Layout      string `json:"layout"`
}

// SWEKernelTask holds parsed metadata and workload counts for one SWE-kernel-bench entry.
type SWEKernelTask struct {
	EntryID        string            `json:"entry_id"`
	Repo           string            `json:"repo"`
	PRURL          string            `json:"pr_url,omitempty"`
	PRTitle        string            `json:"pr_title,omitempty"`
	Description    string            `json:"description,omitempty"`
	SourceType     string            `json:"source_type"`
	TargetType     string            `json:"target_type"`
	Architecture   string            `json:"architecture"`
	MinSM          int               `json:"min_sm,omitempty"`
	VariantKey     string            `json:"variant_key,omitempty"`
	OutputLayouts  []SWEOutputLayout `json:"output_layouts,omitempty"`
	WorkloadNames  []string          `json:"workload_names,omitempty"`
	NumWorkloads   int               `json:"num_workloads"`
	EntryDir       string            `json:"entry_dir"`
	ExportedDir    string            `json:"exported_dir,omitempty"`
	AdapterSpec    string            `json:"adapter_spec,omitempty"`
	OptimizeConfig string            `json:"optimize_config,omitempty"`
}

// SWEKernelImportConfig controls offline discovery, filtering, and campaign-bundle export.
type SWEKernelImportConfig struct {
	EntriesPath string // repo root, src/swe_kernel_bench/entries, or a single entry dir
	OutDir      string // optional output directory to materialize runnable campaign packages
	TargetArch  string // e.g. "sm89", "sm80", "gfx1100", "c600"
	SourceType  string // optional exact filter (e.g. "pytorch", "triton", "cuda")
	TargetType  string // optional exact filter (e.g. "triton", "cuda")
	Query       string // optional case-insensitive substring over entry_id / pr_title / description
	PythonBin   string // python executable in generated adapter-spec.json (defaults to "python3")
}

// SWEKernelImportSummary summarizes matched tasks and any exported campaign bundles.
type SWEKernelImportSummary struct {
	EntriesRoot   string          `json:"entries_root"`
	TotalScanned  int             `json:"total_scanned"`
	MatchedCount  int             `json:"matched_count"`
	ExportedCount int             `json:"exported_count"`
	SharedAdapter string          `json:"shared_adapter,omitempty"`
	Tasks         []SWEKernelTask `json:"tasks"`
}

var (
	reSMArch       = regexp.MustCompile(`(?i)sm[_]?(\d+)`)
	reFullWorkload = regexp.MustCompile(`(?s)FULL_WORKLOADS\s*=\s*\[(.*?)\n\]`)
	reWorkloadCall = regexp.MustCompile(`(?:Workload|_wl)\(\s*(?:name\s*=\s*)?["']([^"']+)["']`)
)

func parseMinSM(arch string) int {
	m := reSMArch.FindStringSubmatch(arch)
	if len(m) < 2 {
		return 0
	}
	v, _ := strconv.Atoi(m[1])
	return v
}

// resolveEntriesRoot accepts a SWE-kernel-bench repo root, entries directory, or single entry dir.
func resolveEntriesRoot(p string) (root string, singleEntry bool, err error) {
	if strings.TrimSpace(p) == "" {
		return "", false, fmt.Errorf("entries path is required")
	}
	abs, err := filepath.Abs(p)
	if err != nil {
		return "", false, err
	}
	if _, serr := os.Stat(filepath.Join(abs, "metadata.yaml")); serr == nil {
		return abs, true, nil
	}
	cand := filepath.Join(abs, "src", "swe_kernel_bench", "entries")
	if st, serr := os.Stat(cand); serr == nil && st.IsDir() {
		return cand, false, nil
	}
	if st, serr := os.Stat(abs); serr == nil && st.IsDir() {
		return abs, false, nil
	}
	return "", false, fmt.Errorf("swe-kernel-bench path not found: %s", p)
}

func unquoteYAMLScalar(s string) string {
	s = strings.TrimSpace(s)
	if len(s) >= 2 && s[0] == '\'' && s[len(s)-1] == '\'' {
		return strings.ReplaceAll(s[1:len(s)-1], "''", "'")
	}
	if len(s) >= 2 && s[0] == '"' && s[len(s)-1] == '"' {
		var out string
		if json.Unmarshal([]byte(s), &out) == nil {
			return out
		}
		return s[1 : len(s)-1]
	}
	return s
}

// parseSWEMetadataYAML parses top-level scalar fields and output_layouts from SWE-kernel-bench's
// metadata.yaml without requiring external YAML libraries in go.mod.
func parseSWEMetadataYAML(raw string) (SWEKernelTask, error) {
	var t SWEKernelTask
	lines := strings.Split(strings.ReplaceAll(raw, "\r\n", "\n"), "\n")
	for i := 0; i < len(lines); i++ {
		line := lines[i]
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		// Only consider top-level keys (zero leading indentation).
		if line[0] == ' ' || line[0] == '\t' || line[0] == '-' {
			continue
		}
		colon := strings.IndexByte(line, ':')
		if colon <= 0 {
			continue
		}
		key := strings.TrimSpace(line[:colon])
		val := strings.TrimSpace(line[colon+1:])

		if key == "output_layouts" {
			var cur *SWEOutputLayout
			for i+1 < len(lines) {
				nxt := lines[i+1]
				nt := strings.TrimSpace(nxt)
				if nt == "" || strings.HasPrefix(nt, "#") {
					i++
					continue
				}
				if nxt[0] != ' ' && nxt[0] != '\t' && nxt[0] != '-' {
					break
				}
				i++
				if strings.HasPrefix(nt, "- ") {
					if cur != nil {
						t.OutputLayouts = append(t.OutputLayouts, *cur)
					}
					cur = &SWEOutputLayout{}
					nt = strings.TrimSpace(strings.TrimPrefix(nt, "- "))
				}
				if cur != nil && strings.Contains(nt, ":") {
					parts := strings.SplitN(nt, ":", 2)
					fk, fv := strings.TrimSpace(parts[0]), unquoteYAMLScalar(parts[1])
					switch fk {
					case "output_index":
						cur.OutputIndex, _ = strconv.Atoi(fv)
					case "layout":
						cur.Layout = fv
					}
				}
			}
			if cur != nil {
				t.OutputLayouts = append(t.OutputLayouts, *cur)
			}
			continue
		}

		// Handle YAML block scalars (`|` or `>`).
		if val == "|" || val == "|-" || val == ">" || val == ">-" {
			sep := "\n"
			if strings.HasPrefix(val, ">") {
				sep = " "
			}
			var parts []string
			for i+1 < len(lines) {
				nxt := lines[i+1]
				if strings.TrimSpace(nxt) == "" {
					i++
					continue
				}
				if nxt[0] != ' ' && nxt[0] != '\t' {
					break
				}
				i++
				parts = append(parts, strings.TrimSpace(nxt))
			}
			val = strings.Join(parts, sep)
		} else if (strings.HasPrefix(val, "'") && !strings.HasSuffix(val, "'")) || val == "'" ||
			(strings.HasPrefix(val, "\"") && (!strings.HasSuffix(val, "\"") || strings.HasSuffix(val, "\\\""))) || val == "\"" {
			quote := val[0]
			var buf strings.Builder
			buf.WriteString(val)
			for i+1 < len(lines) {
				i++
				cont := strings.TrimSpace(lines[i])
				if strings.HasSuffix(buf.String(), `\`) && quote == '"' {
					s := buf.String()
					buf.Reset()
					buf.WriteString(strings.TrimSuffix(s, `\`))
					buf.WriteString(strings.TrimPrefix(cont, `\`))
				} else {
					buf.WriteByte(' ')
					buf.WriteString(cont)
				}
				if len(cont) > 0 && cont[len(cont)-1] == quote && !strings.HasSuffix(cont, `\"`) {
					break
				}
			}
			val = buf.String()
		}
		scalar := unquoteYAMLScalar(val)
		switch key {
		case "repo":
			t.Repo = scalar
		case "pr_url":
			t.PRURL = scalar
		case "pr_title":
			t.PRTitle = scalar
		case "description":
			t.Description = scalar
		case "source_type":
			t.SourceType = scalar
		case "target_type":
			t.TargetType = scalar
		case "architecture":
			t.Architecture = scalar
			t.MinSM = parseMinSM(scalar)
		case "variant_key":
			t.VariantKey = scalar
		}
	}
	return t, nil
}

func extractInfraWorkloads(infraSrc string) []string {
	block := infraSrc
	if m := reFullWorkload.FindStringSubmatch(infraSrc); len(m) >= 2 {
		block = m[1]
	}
	matches := reWorkloadCall.FindAllStringSubmatch(block, -1)
	names := make([]string, 0, len(matches))
	for _, m := range matches {
		if len(m) >= 2 {
			names = append(names, m[1])
		}
	}
	return names
}

func archMatches(task SWEKernelTask, targetArch, explicitTargetType string) bool {
	ta := strings.ToLower(strings.TrimSpace(targetArch))
	if ta == "" {
		return true
	}
	// Non-CUDA targets (ROCm gfx*, MetaX C600/MACA): exclude Hopper+ SM90 TMA/WGMMA tasks,
	// and default to Triton gold targets unless caller explicitly requested another target_type.
	if strings.HasPrefix(ta, "gfx") || strings.Contains(ta, "rocm") || strings.Contains(ta, "c600") || strings.Contains(ta, "maca") {
		if task.MinSM >= 90 {
			return false
		}
		if explicitTargetType == "" && !strings.EqualFold(task.TargetType, "triton") {
			return false
		}
		return true
	}
	if sm := parseMinSM(ta); sm > 0 && task.MinSM > 0 {
		return task.MinSM <= sm
	}
	return true
}

func discoverEntryDirs(root string, single bool) ([]struct{ id, dir string }, error) {
	if single {
		rel := filepath.Base(filepath.Dir(filepath.Dir(root))) + "/" + filepath.Base(filepath.Dir(root)) + "/" + filepath.Base(root)
		return []struct{ id, dir string }{{id: rel, dir: root}}, nil
	}
	manifestPath := filepath.Join(root, "manifest.json")
	if b, err := os.ReadFile(manifestPath); err == nil {
		var m struct {
			Entries []struct {
				EntryID string `json:"entry_id"`
			} `json:"entries"`
		}
		if json.Unmarshal(b, &m) == nil && len(m.Entries) > 0 {
			out := make([]struct{ id, dir string }, 0, len(m.Entries))
			for _, e := range m.Entries {
				out = append(out, struct{ id, dir string }{
					id:  e.EntryID,
					dir: filepath.Join(root, filepath.FromSlash(e.EntryID)),
				})
			}
			return out, nil
		}
	}
	matches, err := filepath.Glob(filepath.Join(root, "*", "*", "*", "metadata.yaml"))
	if err != nil {
		return nil, err
	}
	sort.Strings(matches)
	out := make([]struct{ id, dir string }, 0, len(matches))
	for _, mf := range matches {
		d := filepath.Dir(mf)
		rel, _ := filepath.Rel(root, d)
		out = append(out, struct{ id, dir string }{id: filepath.ToSlash(rel), dir: d})
	}
	return out, nil
}

// ImportSWEKernelBench scans a local SWE-kernel-bench checkout, filters tasks by hardware/language/query,
// and optionally exports self-contained karsi campaign bundles with Gold parity benchmarking.
func ImportSWEKernelBench(cfg SWEKernelImportConfig) (SWEKernelImportSummary, error) {
	root, single, err := resolveEntriesRoot(cfg.EntriesPath)
	if err != nil {
		return SWEKernelImportSummary{}, err
	}
	entries, err := discoverEntryDirs(root, single)
	if err != nil {
		return SWEKernelImportSummary{}, err
	}
	pyBin := strings.TrimSpace(cfg.PythonBin)
	if pyBin == "" {
		pyBin = "python3"
	}
	sum := SWEKernelImportSummary{
		EntriesRoot:  root,
		TotalScanned: len(entries),
	}
	qLow := strings.ToLower(strings.TrimSpace(cfg.Query))

	var sharedAdapterPath string
	if strings.TrimSpace(cfg.OutDir) != "" {
		outAbs, aerr := filepath.Abs(cfg.OutDir)
		if aerr != nil {
			return sum, aerr
		}
		if err := os.MkdirAll(outAbs, 0o755); err != nil {
			return sum, err
		}
		sharedAdapterPath = filepath.Join(outAbs, "skb_karsi_adapter.py")
		if err := os.WriteFile(sharedAdapterPath, []byte(skbAdapterPyTemplate), 0o755); err != nil {
			return sum, err
		}
		sum.SharedAdapter = sharedAdapterPath
	}

	for _, ent := range entries {
		metaBytes, merr := os.ReadFile(filepath.Join(ent.dir, "metadata.yaml"))
		if merr != nil {
			continue
		}
		task, perr := parseSWEMetadataYAML(string(metaBytes))
		if perr != nil {
			continue
		}
		task.EntryID = ent.id
		task.EntryDir = ent.dir
		if infraBytes, ierr := os.ReadFile(filepath.Join(ent.dir, "infra.py")); ierr == nil {
			task.WorkloadNames = extractInfraWorkloads(string(infraBytes))
			task.NumWorkloads = len(task.WorkloadNames)
		}
		if task.NumWorkloads <= 0 {
			task.NumWorkloads = 1
		}

		if cfg.SourceType != "" && !strings.EqualFold(task.SourceType, strings.TrimSpace(cfg.SourceType)) {
			continue
		}
		if cfg.TargetType != "" && !strings.EqualFold(task.TargetType, strings.TrimSpace(cfg.TargetType)) {
			continue
		}
		if !archMatches(task, cfg.TargetArch, strings.TrimSpace(cfg.TargetType)) {
			continue
		}
		if qLow != "" {
			hay := strings.ToLower(task.EntryID + " " + task.PRTitle + " " + task.Description + " " + task.VariantKey)
			if !strings.Contains(hay, qLow) {
				continue
			}
		}

		if sharedAdapterPath != "" {
			if err := exportSKBTaskBundle(&task, filepath.Dir(sharedAdapterPath), pyBin); err != nil {
				return sum, err
			}
			sum.ExportedCount++
		}
		sum.Tasks = append(sum.Tasks, task)
	}
	sum.MatchedCount = len(sum.Tasks)
	return sum, nil
}

func exportSKBTaskBundle(task *SWEKernelTask, outRoot, pyBin string) error {
	slug := strings.NewReplacer("/", "__", "\\", "__", " ", "_").Replace(task.EntryID)
	tdir := filepath.Join(outRoot, slug)
	if err := os.MkdirAll(tdir, 0o755); err != nil {
		return err
	}
	for _, pair := range [][2]string{
		{"source.py", "source.py"},
		{"target.py", "gold.py"},
		{"infra.py", "infra.py"},
	} {
		b, err := os.ReadFile(filepath.Join(task.EntryDir, pair[0]))
		if err != nil {
			return fmt.Errorf("read %s for %s: %w", pair[0], task.EntryID, err)
		}
		if err := os.WriteFile(filepath.Join(tdir, pair[1]), b, 0o644); err != nil {
			return err
		}
	}

	metaDoc := map[string]any{
		"entry_id":       task.EntryID,
		"repo":           task.Repo,
		"pr_url":         task.PRURL,
		"pr_title":       task.PRTitle,
		"source_type":    task.SourceType,
		"target_type":    task.TargetType,
		"architecture":   task.Architecture,
		"output_layouts": task.OutputLayouts,
		"workload_names": task.WorkloadNames,
		"num_workloads":  task.NumWorkloads,
	}
	mb, _ := json.MarshalIndent(metaDoc, "", "  ")
	if err := os.WriteFile(filepath.Join(tdir, "task_meta.json"), append(mb, '\n'), 0o644); err != nil {
		return err
	}

	adapterRel := "{spec_dir}/../skb_karsi_adapter.py"
	specDoc := map[string]any{
		"compile_cmd":       []string{pyBin, adapterRel, "compile", "--task-dir", "{spec_dir}", "--source", "{source}", "--cases", "{cases}", "--cache-dir", "{cache_dir}", "--artifact", "{artifact}"},
		"reference_cmd":     []string{pyBin, adapterRel, "reference", "--task-dir", "{spec_dir}", "--case", "{case}", "--seed", "{seed}", "--out", "{ref_out}"},
		"check_cmd":         []string{pyBin, adapterRel, "check", "--task-dir", "{spec_dir}", "--source", "{source}", "--case", "{case}", "--seed", "{seed}", "--cache-dir", "{cache_dir}", "--ref", "{ref_out}", "--oracle-out", "{oracle_out}"},
		"check_multi_cmd":   []string{pyBin, adapterRel, "check-multi", "--task-dir", "{spec_dir}", "--source", "{source}", "--cases", "{cases}", "--seed", "{seed}", "--cache-dir", "{cache_dir}", "--ref-dir", "{ref_dir}", "--oracle-dir", "{oracle_dir}"},
		"bench_cmd":         []string{pyBin, adapterRel, "bench", "--task-dir", "{spec_dir}", "--source", "{source}", "--case", "{case}", "--seed", "{seed}", "--cache-dir", "{cache_dir}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}", "--timing-mode", "{timing_mode}"},
		"bench_multi_cmd":   []string{pyBin, adapterRel, "bench-multi", "--task-dir", "{spec_dir}", "--source", "{source}", "--cases", "{cases}", "--seed", "{seed}", "--cache-dir", "{cache_dir}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}", "--timing-mode", "{timing_mode}"},
		"harness_files":     []string{"../skb_karsi_adapter.py", "source.py", "infra.py", "task_meta.json"},
		"structured_errors": true,
		"timeout_sec":       600,
		"isolate_env":       []string{"PYTHONDONTWRITEBYTECODE=1"},
	}
	sb, _ := json.MarshalIndent(specDoc, "", "  ")
	specPath := filepath.Join(tdir, "adapter-spec.json")
	if err := os.WriteFile(specPath, append(sb, '\n'), 0o644); err != nil {
		return err
	}

	cases := make([]int, task.NumWorkloads)
	for i := range cases {
		cases[i] = i + 1
	}
	optDoc := map[string]any{
		"control_path":   "./source.py",
		"cases":          cases,
		"objective_mode": "geomean",
		"monitor":        "noop",
		"paired_procs":   4,
		"paired_samples": 15,
		"timing_mode":    "cold",
		"flush_bytes":    268435456,
		"profile_cmd":    []string{pyBin, adapterRel, "profile", "--task-dir", "{spec_dir}", "--source", "{source}", "--case", "{case}", "--cache-dir", "{cache_dir}"},
	}
	ob, _ := json.MarshalIndent(optDoc, "", "  ")
	optPath := filepath.Join(tdir, "optimize-config.json")
	if err := os.WriteFile(optPath, append(ob, '\n'), 0o644); err != nil {
		return err
	}

	task.ExportedDir = tdir
	task.AdapterSpec = specPath
	task.OptimizeConfig = optPath
	return nil
}
