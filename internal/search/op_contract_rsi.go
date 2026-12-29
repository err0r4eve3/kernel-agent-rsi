package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// ContractExtractOptions configures LLM-backed operator formal precondition and micro-counterexample
// extraction via internal/gateway (thinking always enabled) followed by zero-FP verification.
type ContractExtractOptions struct {
	RuntimeRoot       string
	Task              string
	ControlPath       string
	ChampionPaths     []string
	FailedSeedSources []string
	ExistingContract  *harness.OperatorContract
	BaseURL           string
	Model             string
	AllowNoAPIKey     bool
	WorkDir           string
	Python            string // interpreter of the judge; empty keeps the one of the contract
}

// judgePython returns the interpreter that the sealed adapter spec uses for its checks.
func (cs CampaignSpec) judgePython() string {
	if cs.AdapterSpec == "" {
		return ""
	}
	return (&adapter.Runner{BridgeCmd: []string{"--spec", cs.AdapterSpec}}).Python()
}

func (c OptimizeConfig) runtimeRootDir() string {
	if strings.TrimSpace(c.StateFile) != "" {
		// StateFile is <root>/<campaignID>/state.json.
		campDir := filepath.Dir(filepath.Clean(c.StateFile))
		root := filepath.Dir(campDir)
		if root != "" && root != "." {
			return root
		}
	}
	if strings.TrimSpace(c.MemoryRoot) != "" && !store.IsDisabledPath(c.MemoryRoot) {
		clean := filepath.Clean(c.MemoryRoot)
		if filepath.Base(clean) == "memory" {
			return filepath.Dir(clean)
		}
	}
	return store.DefaultRoot()
}

func (c OptimizeConfig) resolveOperatorContract() *harness.OperatorContract {
	task := strings.TrimSpace(c.taskName)
	if task == "" && strings.TrimSpace(c.originControlPath) != "" {
		task = memory.CanonicalTaskName(c.originControlPath)
	}
	if task == "" {
		task = memory.CanonicalTaskName(c.ControlPath)
	}
	root := c.runtimeRootDir()
	if strings.TrimSpace(c.originControlPath) != "" {
		if oc := harness.DiscoverOperatorContractOrNil(root, c.originControlPath, task); oc != nil {
			return oc
		}
	}
	return harness.DiscoverOperatorContractOrNil(root, c.ControlPath, task)
}

// ExtractAndGateOperatorContract extracts formal preconditions and deterministic micro-counterexamples
// through internal/gateway (thinking enabled), enforces 0 false positives against controlPath and all
// CONFIRMED champions, and persists the contract to <runtimeRoot>/contracts/<task>.json.
func ExtractAndGateOperatorContract(ctx context.Context, opts ContractExtractOptions) (harness.OperatorContract, string, error) {
	if strings.TrimSpace(opts.ControlPath) == "" {
		return harness.OperatorContract{}, "", errors.New("control_path is required for operator contract extraction")
	}
	ctrlBytes, err := os.ReadFile(opts.ControlPath)
	if err != nil {
		return harness.OperatorContract{}, "", err
	}
	task := memory.CanonicalTaskName(opts.Task)
	if task == "" {
		task = memory.CanonicalTaskName(opts.ControlPath)
	}
	if task == "" {
		return harness.OperatorContract{}, "", errors.New("cannot derive canonical task name for operator contract")
	}
	if strings.TrimSpace(opts.BaseURL) == "" || strings.TrimSpace(opts.Model) == "" {
		return harness.OperatorContract{}, "", errors.New("gateway base_url and model are required for LLM contract extraction")
	}
	temp := 0.1
	guided := true
	respJSON := true
	client := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"contract_extractor": {
			Name:               "contract_extractor",
			BaseURL:            strings.TrimSpace(opts.BaseURL),
			Model:              strings.TrimSpace(opts.Model),
			APIKeyEnv:          "OPENAI_API_KEY",
			AllowNoAPIKey:      opts.AllowNoAPIKey,
			ThinkingDialect:    gateway.DialectAuto,
			ThinkingMode:       gateway.ThinkingHigh,
			MaxTokens:          16384,
			Temperature:        &temp,
			ResponseFormatJSON: respJSON,
			GuidedJSON:         guided,
			Concurrency:        1,
		},
	})

	origin := "spec_s0"
	var seedSection string
	if len(opts.FailedSeedSources) > 0 {
		origin = "wave1_s1"
		var sb strings.Builder
		sb.WriteString("\n\n## Historical FAIL_CHECK Escape Seed(s)\n")
		for i, s := range opts.FailedSeedSources {
			if i >= 2 {
				break
			}
			fmt.Fprintf(&sb, "### Failed Seed %d\n```\n%s\n```\n", i+1, clipMiddle(s, 4000))
		}
		seedSection = sb.String()
	}

	sysPrompt := "You extract formal operator preconditions and deterministic process-isolated micro-counterexamples. Return ONLY valid JSON matching schema karsi-op-contract/v1 with keys: schema, task, signature, preconditions ([{id, category, statement}]), and micro_cases ([{name, precondition_id, summary, script_body}]). Every micro_case must pass 100% on the reference/control implementation and exit non-zero only on genuine semantic/indexing/numerical/purity violations. On a violation, print one line \"<precondition id>: <message>\" to stderr. Exit with code 77 only when the host lacks torch or a GPU, and decide that before you load the candidate. Tensor.clone() packs a non-contiguous view, so copy the storage with its offset and strides when a probe tests strides."
	userPrompt := fmt.Sprintf("Task: %s\nReference / Control (%s):\n```\n%s\n```%s",
		task, filepath.Base(opts.ControlPath), clipMiddle(string(ctrlBytes), 8000), seedSection)

	resp, err := client.Chat(ctx, gateway.ChatRequest{
		Role: "contract_extractor",
		Messages: []gateway.Message{
			{Role: "system", Content: sysPrompt},
			{Role: "user", Content: userPrompt},
		},
		Temperature:        &temp,
		ResponseFormatJSON: &respJSON,
		GuidedJSON:         &guided,
		ResponseSchema:     operatorContractJSONSchema(),
	})
	if err != nil {
		return harness.OperatorContract{}, "", fmt.Errorf("gateway contract extraction: %w", err)
	}
	rawJSON := strings.TrimSpace(resp.Content)
	if resp.ToolJSONRepaired && strings.TrimSpace(resp.RepairedSource) != "" {
		rawJSON = strings.TrimSpace(resp.RepairedSource)
	}
	rawJSON = stripMarkdownFence(rawJSON)
	var contract harness.OperatorContract
	if uerr := json.Unmarshal([]byte(rawJSON), &contract); uerr != nil {
		return harness.OperatorContract{}, "", fmt.Errorf("decode extracted contract JSON: %w", uerr)
	}
	contract.Schema = harness.OperatorContractSchemaV1
	contract.Task = task
	if contract.SourceOrigin == "" {
		contract.SourceOrigin = origin
	}
	if opts.ExistingContract != nil {
		contract = mergeOperatorContracts(*opts.ExistingContract, contract, origin)
	}
	contract = *contract.WithInterpreter(opts.Python)
	if err := harness.VerifyContractZeroFP(ctx, &contract, opts.ControlPath, opts.ChampionPaths, opts.WorkDir); err != nil {
		return harness.OperatorContract{}, "", fmt.Errorf("zero-FP contract gate rejected extracted contract: %w", err)
	}
	outPath := store.ContractPath(opts.RuntimeRoot, task)
	saved, err := harness.SaveOperatorContract(outPath, contract)
	if err != nil {
		return harness.OperatorContract{}, "", err
	}
	return saved, outPath, nil
}

func mergeOperatorContracts(base, next harness.OperatorContract, origin string) harness.OperatorContract {
	seenPre := make(map[string]bool, len(base.Preconditions))
	mergedPre := append([]harness.PreconditionSpec(nil), base.Preconditions...)
	for _, p := range mergedPre {
		seenPre[p.ID] = true
	}
	for _, p := range next.Preconditions {
		if !seenPre[p.ID] {
			seenPre[p.ID] = true
			mergedPre = append(mergedPre, p)
		}
	}
	seenCase := make(map[string]bool, len(base.MicroCases))
	mergedCases := append([]harness.MicroCounterexampleSpec(nil), base.MicroCases...)
	for _, mc := range mergedCases {
		seenCase[mc.Name] = true
	}
	for _, mc := range next.MicroCases {
		if !seenCase[mc.Name] {
			seenCase[mc.Name] = true
			mergedCases = append(mergedCases, mc)
		}
	}
	next.Preconditions = mergedPre
	next.MicroCases = mergedCases
	if len(next.RunnerCmd) == 0 {
		next.RunnerCmd = base.RunnerCmd
	}
	if next.Signature == "" {
		next.Signature = base.Signature
	}
	next.SourceOrigin = origin
	next.VerifiedChampionSHAs = append(append([]string(nil), base.VerifiedChampionSHAs...), next.VerifiedChampionSHAs...)
	return next
}

func operatorContractJSONSchema() map[string]any {
	return map[string]any{
		"type":     "object",
		"required": []string{"task", "preconditions"},
		"properties": map[string]any{
			"schema":        map[string]any{"type": "string"},
			"task":          map[string]any{"type": "string"},
			"signature":     map[string]any{"type": "string"},
			"preconditions": map[string]any{"type": "array"},
			"micro_cases":   map[string]any{"type": "array"},
		},
	}
}

func stripMarkdownFence(s string) string {
	s = strings.TrimSpace(s)
	if strings.HasPrefix(s, "```") {
		if nl := strings.IndexByte(s, '\n'); nl >= 0 {
			s = s[nl+1:]
		}
		if idx := strings.LastIndex(s, "```"); idx >= 0 {
			s = s[:idx]
		}
	}
	return strings.TrimSpace(s)
}

func shouldEnsureCampaignContract(root string, cfg OptimizeConfig) bool {
	if store.IsDisabledPath(root) {
		return false
	}
	if strings.TrimSpace(os.Getenv("KARSI_CONTRACT_MODEL")) != "" &&
		(strings.TrimSpace(os.Getenv("KARSI_LLM_BASE_URL")) != "" || strings.TrimSpace(os.Getenv("OPENAI_BASE_URL")) != "") {
		return true
	}
	task := holdoutTask(cfg)
	if task == "" {
		task = memory.CanonicalTaskName(cfg.ControlPath)
	}
	if task == "" {
		return false
	}
	if existing, err := harness.LoadOperatorContract(store.ContractPath(root, task)); err == nil && existing != nil {
		return true // cheap when it is already verified on this control
	}
	shipped, _, err := harness.DiscoverOperatorContract("", cfg.ControlPath, task)
	return err == nil && shipped != nil
}

// EnsureCampaignContract promotes a shipped operator contract or extracts an S0 contract via internal/gateway
// into <root>/contracts/<task>.json after passing zero-FP verification against baseline and known champions.
func (s *CampaignService) EnsureCampaignContract(ctx context.Context, campaignID, baseURL, model string) (*harness.OperatorContract, string, error) {
	if s == nil || store.IsDisabledPath(s.Root) {
		return nil, "", nil
	}
	o, closeDB, err := s.open(ctx, campaignID)
	if err != nil {
		return nil, "", err
	}
	defer closeDB()

	task := holdoutTask(o.spec.Optimize)
	if task == "" {
		task = memory.CanonicalTaskName(o.spec.Optimize.ControlPath)
	}
	if task == "" {
		task = memory.CanonicalTaskName(o.baseline)
	}
	if task == "" {
		return nil, "", nil
	}
	runtimePath := store.ContractPath(s.Root, task)
	python := o.spec.judgePython()

	ctrlPath := o.SourcePath(o.contract.BaselineSHA256, filepath.Ext(o.baseline))
	if _, serr := os.Stat(ctrlPath); serr != nil {
		ctrlPath = o.baseline
	}
	champs := s.collectConfirmedChampionSources(ctx, o.DB, task, filepath.Ext(o.baseline))

	// 1. A contract of an earlier campaign is used as it is, and stamped once its checks have run on this control.
	if existing, lerr := harness.LoadOperatorContract(runtimePath); lerr == nil && existing != nil {
		if existing.ControlVerifiedSHA == o.contract.BaselineSHA256 {
			return existing, runtimePath, nil
		}
		existing = existing.WithInterpreter(python)
		if verr := harness.VerifyContractZeroFP(ctx, existing, ctrlPath, champs, filepath.Join(o.Dir, "eval")); verr != nil {
			recordEngineRSIFailure(context.WithoutCancel(ctx), o.DB, o.ID, "contract:runtime_not_verified", verr)
			return existing, runtimePath, nil
		}
		saved, werr := harness.SaveOperatorContract(runtimePath, *existing)
		if werr != nil {
			return existing, runtimePath, werr
		}
		return &saved, runtimePath, nil
	}

	// 2. Check colocated or shipped adapter contracts and copy into <root>/contracts/<task>.json after 0-FP verification.
	shipped, shippedPath, derr := harness.DiscoverOperatorContract("", o.spec.Optimize.ControlPath, task)
	if (derr != nil || shipped == nil) && o.baseline != o.spec.Optimize.ControlPath {
		shipped, shippedPath, derr = harness.DiscoverOperatorContract("", o.baseline, task)
	}
	if derr == nil && shipped != nil && shippedPath != runtimePath {
		shipped = shipped.WithInterpreter(python)
		if verr := harness.VerifyContractZeroFP(ctx, shipped, ctrlPath, champs, filepath.Join(o.Dir, "eval")); verr == nil {
			saved, werr := harness.SaveOperatorContract(runtimePath, *shipped)
			if werr != nil {
				return shipped, shippedPath, werr
			}
			return &saved, runtimePath, nil
		} else {
			recordEngineRSIFailure(context.WithoutCancel(ctx), o.DB, o.ID, "contract:shipped_zero_fp_failed", verr)
			if errors.Is(verr, harness.ErrContractUnverified) {
				// Its static checks still help. Without a copy under root, the next campaign tries again.
				return shipped, shippedPath, nil
			}
		}
	}

	// 3. Otherwise extract S0 via internal/gateway when an upstream LLM endpoint is configured.
	if strings.TrimSpace(baseURL) == "" {
		baseURL = strings.TrimSpace(os.Getenv("KARSI_LLM_BASE_URL"))
		if baseURL == "" {
			baseURL = strings.TrimSpace(os.Getenv("OPENAI_BASE_URL"))
		}
	}
	if strings.TrimSpace(model) == "" {
		model = strings.TrimSpace(os.Getenv("KARSI_CONTRACT_MODEL"))
	}
	if strings.TrimSpace(baseURL) == "" || strings.TrimSpace(model) == "" {
		return nil, "", nil
	}
	saved, path, err := ExtractAndGateOperatorContract(ctx, ContractExtractOptions{
		RuntimeRoot:   s.Root,
		Task:          task,
		ControlPath:   ctrlPath,
		ChampionPaths: champs,
		BaseURL:       baseURL,
		Model:         model,
		AllowNoAPIKey: os.Getenv("OPENAI_API_KEY") == "",
		WorkDir:       filepath.Join(o.Dir, "eval"),
		Python:        python,
	})
	if err != nil {
		return nil, "", err
	}
	return &saved, path, nil
}

func (s *CampaignService) collectConfirmedChampionSources(ctx context.Context, db *store.DB, task, ext string) []string {
	if db == nil || task == "" {
		return nil
	}
	ids, err := db.ListCampaignIDs(ctx)
	if err != nil {
		return nil
	}
	var paths []string
	tmpDir := filepath.Join(store.ContractsDir(s.Root), ".champ-cache")
	for _, cid := range ids {
		cRow, cerr := db.GetCampaign(ctx, cid)
		if cerr != nil {
			continue
		}
		var cSpec CampaignSpec
		if json.Unmarshal([]byte(cRow.MetadataJSON), &cSpec) != nil {
			continue
		}
		candTask := holdoutTask(cSpec.Optimize)
		if candTask == "" {
			candTask = memory.CanonicalTaskName(cSpec.Optimize.ControlPath)
		}
		if candTask != task {
			continue
		}
		subs, lerr := db.ListSubmissions(ctx, cid, store.SubmissionDone)
		if lerr != nil {
			continue
		}
		for _, sub := range subs {
			if sub.Purpose != store.PurposeConfirm {
				continue
			}
			var co ConfirmOutcome
			if json.Unmarshal([]byte(sub.ResultJSON), &co) != nil || co.Verdict != "CONFIRMED" || co.SourceSHA == "" {
				continue
			}
			src, ok, gerr := db.GetCampaignSource(ctx, cid, co.SourceSHA)
			if gerr != nil || !ok || strings.TrimSpace(src.Content) == "" {
				continue
			}
			if err := os.MkdirAll(tmpDir, 0o755); err != nil {
				continue
			}
			e := src.Ext
			if e == "" {
				e = ext
			}
			p := filepath.Join(tmpDir, co.SourceSHA+e)
			if _, serr := os.Stat(p); serr != nil {
				if os.WriteFile(p, []byte(src.Content), 0o644) != nil {
					continue
				}
			}
			paths = append(paths, p)
			if len(paths) >= 8 {
				return paths
			}
		}
	}
	return paths
}

func (s *CampaignService) settleCampaignContractOnClose(ctx context.Context, o *openCampaign) error {
	if s == nil || o == nil || o.DB == nil || store.IsDisabledPath(s.Root) {
		return nil
	}
	task := holdoutTask(o.spec.Optimize)
	if task == "" {
		task = memory.CanonicalTaskName(o.spec.Optimize.ControlPath)
	}
	if task == "" {
		task = memory.CanonicalTaskName(o.baseline)
	}
	if task == "" {
		return nil
	}
	cPath := store.ContractPath(s.Root, task)
	contract, _, err := harness.DiscoverOperatorContract(s.Root, o.spec.Optimize.ControlPath, task)
	if err != nil {
		return err
	}
	contract = contract.WithInterpreter(o.spec.judgePython())
	ctrlPath := o.SourcePath(o.contract.BaselineSHA256, filepath.Ext(o.baseline))
	if _, serr := os.Stat(ctrlPath); serr != nil {
		ctrlPath = o.baseline
	}

	subs, err := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone)
	if err != nil {
		return err
	}
	var champPath string
	for _, sub := range subs {
		if sub.Purpose == store.PurposeConfirm {
			var co ConfirmOutcome
			if json.Unmarshal([]byte(sub.ResultJSON), &co) == nil && co.Verdict == "CONFIRMED" && co.SourceSHA != "" {
				p := o.SourcePath(co.SourceSHA, filepath.Ext(o.baseline))
				if _, serr := os.Stat(p); serr == nil {
					champPath = p
				}
			}
		}
	}
	if contract != nil && champPath != "" {
		_, changed, rerr := harness.RatchetContractAgainstChampion(ctx, contract, ctrlPath, champPath, filepath.Join(o.Dir, "eval"))
		if rerr != nil {
			return rerr
		}
		if changed {
			saved, werr := harness.SaveOperatorContract(cPath, *contract)
			if werr != nil {
				return werr
			}
			contract = &saved
		}
	}

	// Optional S1 evolution when FAIL_CHECK escapes occurred and gateway env is configured.
	baseURL := strings.TrimSpace(os.Getenv("KARSI_LLM_BASE_URL"))
	if baseURL == "" {
		baseURL = strings.TrimSpace(os.Getenv("OPENAI_BASE_URL"))
	}
	model := strings.TrimSpace(os.Getenv("KARSI_CONTRACT_MODEL"))
	if baseURL == "" || model == "" {
		return nil
	}
	var escapedSeeds []string
	for _, sub := range subs {
		if sub.Purpose != campaign.PurposeQuick && sub.Purpose != campaign.PurposeScore {
			continue
		}
		if !failedCheck(sub) || extractWhiteboxMicroFeedback(sub) != "" { // a probe already catches it
			continue
		}
		if src, ok, gerr := o.DB.GetCampaignSource(ctx, o.ID, sub.SourceSHA256); gerr == nil && ok && strings.TrimSpace(src.Content) != "" {
			escapedSeeds = append(escapedSeeds, src.Content)
		}
	}
	if len(escapedSeeds) == 0 {
		return nil
	}
	champs := s.collectConfirmedChampionSources(ctx, o.DB, task, filepath.Ext(o.baseline))
	if champPath != "" {
		champs = append(champs, champPath)
	}
	_, _, err = ExtractAndGateOperatorContract(ctx, ContractExtractOptions{
		RuntimeRoot:       s.Root,
		Task:              task,
		ControlPath:       ctrlPath,
		ChampionPaths:     champs,
		FailedSeedSources: escapedSeeds,
		ExistingContract:  contract,
		BaseURL:           baseURL,
		Model:             model,
		AllowNoAPIKey:     os.Getenv("OPENAI_API_KEY") == "",
		WorkDir:           filepath.Join(o.Dir, "eval"),
		Python:            o.spec.judgePython(),
	})
	// The close does not depend on this optional step, and a retry at every finish would pay for the model again.
	recordEngineRSIFailure(ctx, o.DB, o.ID, "contract:s1_extract_failed", err)
	return nil
}

func extractWhiteboxMicroFeedback(sub store.Submission) string {
	if strings.TrimSpace(sub.ResultJSON) == "" {
		return ""
	}
	var payload struct {
		Verdict                string                   `json:"verdict"`
		Stage                  string                   `json:"stage"`
		FailedMicroCase        string                   `json:"failed_micro_case"`
		ViolatedPreconditionID string                   `json:"violated_precondition_id"`
		PreconditionStatement  string                   `json:"precondition_statement"`
		MicroDiagnostic        string                   `json:"micro_diagnostic"`
		MicroFailure           *harness.MicroEvalReport `json:"micro_failure"`
	}
	if json.Unmarshal([]byte(sub.ResultJSON), &payload) != nil {
		return ""
	}
	if payload.MicroFailure != nil && !payload.MicroFailure.Passed {
		return payload.MicroFailure.SummaryLine()
	}
	if payload.Stage == "T1_MICRO" || payload.FailedMicroCase != "" || payload.ViolatedPreconditionID != "" {
		rep := harness.MicroEvalReport{
			Passed:                 false,
			Stage:                  "micro",
			FailedCase:             payload.FailedMicroCase,
			ViolatedPreconditionID: payload.ViolatedPreconditionID,
			PreconditionStatement:  payload.PreconditionStatement,
			Diagnostic:             payload.MicroDiagnostic,
		}
		return rep.SummaryLine()
	}
	return ""
}
