package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

func buildAgentModeSystemPrompt(staticPrefix string) string {
	sys := "You are an autonomous GPU kernel optimization engineer leading a white-box, attributable search loop. " +
		"You choose which archived node to branch from (`list_archive`, `checkout_parent`), inspect and edit code (`read_hashlines`, `lint_and_check_patch`), " +
		"consult hardware/KB cards (`kb_search`, `kb_get`, `hw_get`), run fast multi-shape experiments (`quick_eval`, `profile_kernel`), " +
		"delegate discrete parameter sweeps to the zero-LLM engine (`sweep_knobs`), and promote verified breakthroughs or structural stepping-stones (`promote_candidate`). " +
		"Every experiment and promotion MUST be white-box attributable: state a concrete `mechanism_tag`, a single falsifiable `hypothesis`, and `evidence_refs` (KB card IDs, profiler stalls, or lagging cases). " +
		"Never modify protected regions, tolerances, or timing harnesses."
	if strings.TrimSpace(staticPrefix) != "" {
		sys += "\n\n" + strings.TrimSpace(staticPrefix)
	}
	return sys
}

func (r *optimizeRun) agentGatewayClient() (*gateway.LLMClient, string, error) {
	if r.cfg.OrchestrateClient != nil {
		role := "strong_proposer"
		if _, ok := r.cfg.OrchestrateClient.Roles[role]; !ok {
			for k := range r.cfg.OrchestrateClient.Roles {
				role = k
				break
			}
		}
		return r.cfg.OrchestrateClient, role, nil
	}
	if op, ok := r.cfg.Proposer.(*OpenAICompatProposer); ok && op != nil {
		base, model := op.resolveEndpoint()
		cl, role := op.gatewayFor(base, model, false, nil)
		return cl, role, nil
	}
	return nil, "", fmt.Errorf("orchestrator-mode=agent requires OrchestrateClient or OpenAICompatProposer")
}

// runAgentMode inverts outer-loop control: the model leads lineage selection, hypothesis testing,
// knob sweeps, and promotion inside a persistent session with stagnation Epoch resets, while Go+Rust
// deterministically enforces T0/Oracle/T2 gates, attribution.jsonl logging, and confirmChampion.
func (r *optimizeRun) runAgentMode(ctx context.Context) error {
	client, role, err := r.agentGatewayClient()
	if err != nil {
		return err
	}

	maxPromotions := maxInt(1, r.cfg.Budget)
	maxTurns := maxInt(12, maxPromotions*maxInt(6, r.cfg.MaxToolTurns))
	if maxTurns > 96 {
		maxTurns = 96
	}
	stagnationLimit := 3
	if r.cfg.ShortBudget {
		stagnationLimit = 2
	}
	epochTurnLimit := maxInt(8, r.cfg.MaxToolTurns*2)

	parentID, parentSrc := r.initialAgentParent()
	draftSrc := parentSrc
	lastFam := "general"
	lastHyp := ""
	var lastRefs []string
	lastAutofixCount := 0

	epoch := 1
	promotions := 0
	barrenStreak := 0
	turnsSinceProgress := 0
	doneRequested := false

	filePath := "candidate" + r.ext
	if r.ext == "" {
		filePath = "candidate.cu"
	}

	exclBackends, prefBackends, reqArch, reqWave := deriveKBScope(r.cfg.ArchSpec, r.ext)
	var pubHWDirs []string
	if pub := memory.DiscoverPublicHardwareDir(r.cfg.HardwareDir); pub != "" {
		pubHWDirs = []string{pub}
	}

	tracker := &tools.SessionTracker{}
	evalSeq := 0
	sweepSeq := 0

	reg := tools.NewBuiltinRegistry(tools.BuiltinConfig{
		Verifier:           r.cfg.Verifier,
		KB:                 r.cfg.KBStore,
		KBScope:            kb.SearchOptions{ExcludeBackends: exclBackends, PreferBackends: prefBackends, RequireArch: reqArch, RequireWaveMode: reqWave},
		PublicHardwareDirs: pubHWDirs,
		Memory:             r.cfg.MemoryStore,
		Policy:             r.cfg.LintPolicy,
		ArchSpec:           r.cfg.ArchSpec,
		EvolvedRules:       r.evolvedRules,
		DefaultAutoFix:     true,
		AllowWholeFile:     !r.cfg.ForbidWholeFile,
		MaxEdits:           maxInt(32, r.cfg.MaxEdits),
		MaxReplaceBytes:    maxInt(65536, r.cfg.MaxReplaceBytes),
		ProtectedPatterns:  r.cfg.ProtectedPatterns,
		SourceProvider: func() tools.SourceSnapshot {
			return tools.SourceSnapshot{
				ParentSource: draftSrc,
				ProtectBase:  string(r.ctrlRaw),
				FilePath:     filePath,
			}
		},
		OnPatchChecked: func(res tools.LintPatchResult, edits []patch.EditOp, ovr map[string]string) {
			tracker.Record(res, edits, ovr)
			if res.OK && strings.TrimSpace(res.PatchedSource) != "" {
				draftSrc = res.PatchedSource
				lastAutofixCount = len(res.AutofixActions)
				if lastAutofixCount > 0 {
					r.mu.Lock()
					r.sum.Telemetry.AutoRepairsApplied += lastAutofixCount
					r.mu.Unlock()
				}
			}
		},
		QuickEvalFn: func(ectx context.Context, src string, cases []int) (any, error) {
			evalSeq++
			t0 := time.Now()
			pctx := withQuickEvalParent(ectx, parentID, parentSrc)
			out, qerr := r.toolQuickEval(pctx, src, cases)
			durMs := time.Since(t0).Milliseconds()
			r.mu.Lock()
			r.totalEvalMs += durMs
			r.mu.Unlock()
			if m, ok := out.(map[string]any); ok {
				hunks, added, removed := countSourceDiffStats(parentSrc, src)
				verd, _ := m["verdict"].(string)
				passed, _ := m["passed"].(bool)
				spRoot, _ := m["objective_speedup"].(float64)
				spParent, _ := m["parent_speedup"].(float64)
				wSOL, _ := m["weighted_sol"].(float64)
				var buckets []BucketPerf
				if b, bok := m["buckets"].([]BucketPerf); bok {
					buckets = b
				}
				var tailRegs []int
				if tr, tok := m["tail_regression_cases"].([]int); tok {
					tailRegs = tr
				}
				blocked := ""
				if es, eok := m["error_stage"].(string); eok && es != "" {
					blocked = es
				}
				deltaParentPct := 0.0
				if spParent > 0 {
					deltaParentPct = round3(100.0 * (1.0 - 1.0/spParent))
				} else if parentID == "root" && spRoot > 0 {
					deltaParentPct = round3(100.0 * (1.0 - 1.0/spRoot))
				}
				gainRootPct := 0.0
				if spRoot > 0 {
					gainRootPct = round3(100.0 * (1.0 - 1.0/spRoot))
				}
				r.appendAttribution(ectx, AttributionRecord{
					Kind:                "quick_eval",
					StepID:              fmt.Sprintf("%sqe%02d", r.idPrefix, evalSeq),
					Iteration:           promotions,
					Epoch:               epoch,
					ParentID:            parentID,
					MechanismTag:        lastFam,
					Hypothesis:          lastHyp,
					EvidenceRefs:        lastRefs,
					CanonicalCodeHash:   CanonicalCodeHash(src),
					HunkCount:           hunks,
					LinesAdded:          added,
					LinesRemoved:        removed,
					AutofixCount:        lastAutofixCount,
					Verdict:             verd,
					Valid:               passed && (spParent >= 1.0 || (parentID == "root" && spRoot > 1.0)),
					GainVsRootPct:       gainRootPct,
					DeltaVsParentPct:    deltaParentPct,
					SpeedupVsRoot:       spRoot,
					SpeedupVsParent:     spParent,
					WeightedSOL:         wSOL,
					Buckets:             buckets,
					TailRegressionCases: tailRegs,
					GPUEvalMs:           durMs,
					GateBlockedBy:       blocked,
				})
			}
			return out, qerr
		},
		ProfileKernelFn: r.toolProfileKernel,
	})

	// Register the 5 model-led white-box lineage & attribution tools on the shared L1 Registry.
	r.registerAgentControlTools(reg, agentToolHooks{
		activeParentID: func() string { return parentID },
		checkout: func(id, src string) {
			parentID, parentSrc, draftSrc = id, src, src
			lastFam, lastHyp, lastRefs, lastAutofixCount = "general", "", nil, 0
		},
		currentDraft: func() (string, string, string) {
			return parentID, parentSrc, draftSrc
		},
		setDraft: func(src string) {
			draftSrc = src
		},
		nextSweepID: func() string {
			sweepSeq++
			return fmt.Sprintf("%sagent-sweep-%02d", r.idPrefix, sweepSeq)
		},
		promote: func(pctx context.Context, mech, hyp string, refs []string, stageStone bool) (map[string]any, error) {
			lastFam, lastHyp, lastRefs = mech, hyp, refs
			snap := loopSnapshot{
				iter:         promotions,
				parentID:     parentID,
				parentSource: parentSrc,
				rec:          ActionRecommendation{ParentID: parentID, Family: mech, TargetCases: r.cfg.Cases},
			}
			ttl := 0
			if stageStone {
				ttl = 2
			}
			prop := ProposalResponse{
				CandidateSource: draftSrc,
				Family:          mech,
				Hypothesis:      hyp,
				EvidenceRefs:    refs,
				AutofixCount:    lastAutofixCount,
				precheckedDraft: true,
			}
			lastAutofixCount = 0
			out := r.evalProposal(pctx, evalRequest{
				snap:       snap,
				prop:       prop,
				stagingTTL: ttl,
			})
			if out.err != nil {
				return nil, out.err
			}
			promotions++
			r.sum.IterationsRun = promotions

			var latest *Candidate
			r.mu.Lock()
			if len(r.arch.All) > 0 {
				latest = r.arch.All[len(r.arch.All)-1]
			}
			r.mu.Unlock()

			progressed := out.hadValid || out.staged
			if progressed {
				barrenStreak = 0
				turnsSinceProgress = 0
				if latest != nil && (latest.Valid || out.staged) {
					if src, ok := r.measuredSource(latest); ok {
						parentID, parentSrc, draftSrc = latest.ID, src, src
					}
				}
			} else {
				barrenStreak++
			}
			reply := map[string]any{
				"ok":                  true,
				"improved_parent":     out.hadValid,
				"staged_stepping":     out.staged,
				"active_parent_id":    parentID,
				"promotions_used":     promotions,
				"promotions_budget":   maxPromotions,
				"summary":             out.summary,
				"barren_streak":       barrenStreak,
			}
			if latest != nil {
				reply["node_id"] = latest.ID
				reply["verdict"] = latest.Verdict
				reply["gain_vs_root_pct"] = round3(latest.SpeedupPct)
				reply["delta_vs_parent_pct"] = round3(latest.ParentDeltaPct)
			}
			return reply, nil
		},
		finish: func() {
			doneRequested = true
		},
	})

	toolNames := []string{
		"list_archive", "checkout_parent", "read_hashlines", "lint_and_check_patch",
		"quick_eval", "sweep_knobs", "promote_candidate", "finish_search",
	}
	if r.cfg.T1Resident != nil || len(r.cfg.ProfileCmd) > 0 || r.cfg.ProfilerBackend != "" {
		toolNames = append(toolNames, "profile_kernel")
	}
	if r.cfg.KBStore != nil {
		toolNames = append(toolNames, "kb_search", "kb_get")
	}
	if r.cfg.MemoryStore != nil {
		toolNames = append(toolNames, "closed_index", "hw_get", "hw_record")
	}
	toolSpecs := reg.OpenAITools(toolNames...)

	sysPrompt := buildAgentModeSystemPrompt(r.staticPrefix)
	msgs := []gateway.Message{
		{Role: "system", Content: sysPrompt},
		{Role: "user", Content: r.buildAgentEpochBrief(epoch, parentID, parentSrc, "initial start")},
	}

	for turn := 1; turn <= maxTurns; turn++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		if r.wallBudgetReached() {
			return errWallBudgetReached
		}
		if doneRequested || promotions >= maxPromotions {
			break
		}

		resp, cerr := client.Chat(ctx, gateway.ChatRequest{
			Role:     role,
			Messages: msgs,
			Tools:    toolSpecs,
			ToolChoice: "auto",
		})
		var turnProp ProposalResponse
		if cerr == nil {
			turnProp = ProposalResponse{
				LLMCallCount:       1,
				InputTokens:        resp.Usage.PromptTokens,
				CachedPromptTokens: resp.Usage.CachedTokens,
				OutputTokens:       resp.Usage.CompletionTokens,
				ReasoningTokens:    resp.Usage.ReasoningTokens,
				LengthTruncations:  resp.LengthTruncations,
				RetriedNoThinking:  resp.RetriedWithoutThinking,
				FinishReason:       resp.FinishReason,
				TotalMs:            resp.TotalMs,
				TokensPerSec:       resp.TokensPerSec,
			}
		} else {
			turnProp = ProposalResponse{LLMCallCount: 1, FailedLLMCallCount: 1}
		}
		r.recordLLMCallCounts(turnProp, cerr, true)
		r.recordPromptTokens(turnProp)
		if cerr != nil {
			r.recordFailureDigest("agent llm error: " + cerr.Error())
			if nerr := r.noteLLMResult(ctx, cerr); nerr != nil {
				return nerr
			}
			continue
		}
		r.llmFailures = 0
		turnsSinceProgress++

		if len(resp.ToolCalls) == 0 {
			msgs = append(msgs,
				gateway.Message{Role: "assistant", Content: resp.Content, ReasoningContent: resp.Reasoning},
				gateway.Message{Role: "user", Content: "Use the tools to inspect (`list_archive`/`read_hashlines`), edit (`lint_and_check_patch`), test (`quick_eval`), tune (`sweep_knobs`), promote (`promote_candidate`), or finish (`finish_search`)."},
			)
		} else {
			msgs = append(msgs, gateway.Message{
				Role:             "assistant",
				Content:          resp.Content,
				ReasoningContent: resp.Reasoning,
				ToolCalls:        resp.ToolCalls,
			})
			for _, tc := range resp.ToolCalls {
				if tc.Function.Name == "lint_and_check_patch" {
					var meta struct {
						Hypothesis   string   `json:"hypothesis"`
						Family       string   `json:"family"`
						EvidenceRefs []string `json:"evidence_refs"`
					}
					_ = json.Unmarshal([]byte(tc.Function.Arguments), &meta)
					if strings.TrimSpace(meta.Family) != "" {
						lastFam = strings.TrimSpace(meta.Family)
					}
					if strings.TrimSpace(meta.Hypothesis) != "" {
						lastHyp = strings.TrimSpace(meta.Hypothesis)
					}
					if len(meta.EvidenceRefs) > 0 {
						lastRefs = meta.EvidenceRefs
					}
				}
				tr := reg.Dispatch(ctx, tc.Function.Name, json.RawMessage(tc.Function.Arguments))
				msgs = append(msgs, gateway.Message{
					Role:       "tool",
					ToolCallID: tc.ID,
					Content:    tr.RawJSON,
				})
				if stopsRun(ctx, ctx.Err()) {
					return ctx.Err()
				}
				if doneRequested || promotions >= maxPromotions || r.wallBudgetReached() {
					break
				}
			}
		}

		if doneRequested || promotions >= maxPromotions {
			break
		}
		if r.wallBudgetReached() {
			return errWallBudgetReached
		}

		// Automatic White-Box Epoch Reset on barren stagnation or long unproductive dialog.
		if barrenStreak >= stagnationLimit || turnsSinceProgress >= epochTurnLimit {
			reason := fmt.Sprintf("stagnation reset (barren_promotions=%d, turns_since_progress=%d)", barrenStreak, turnsSinceProgress)
			epoch++
			barrenStreak = 0
			turnsSinceProgress = 0
			r.sum.Telemetry.AgentEpochResets++
			r.sum.Telemetry.EpochCompactions++
			parentID, parentSrc = r.initialAgentParent()
			draftSrc = parentSrc
			lastFam, lastHyp, lastRefs, lastAutofixCount = "general", "", nil, 0
			r.appendAttribution(ctx, AttributionRecord{
				Kind:       "epoch_reset",
				StepID:     fmt.Sprintf("%sepoch-%d", r.idPrefix, epoch),
				Iteration:  promotions,
				Epoch:      epoch,
				ParentID:   parentID,
				Verdict:    "EPOCH_RESET",
				Hypothesis: reason,
			})
			msgs = []gateway.Message{
				{Role: "system", Content: sysPrompt},
				{Role: "user", Content: r.buildAgentEpochBrief(epoch, parentID, parentSrc, reason)},
			}
		}
	}

	// If the agent edited and verified a faster draft in quick_eval without calling promote_candidate
	// before running out of turns, promote it once so verified work is not lost.
	if !doneRequested && promotions < maxPromotions && !r.wallBudgetReached() && CanonicalCodeHash(draftSrc) != CanonicalCodeHash(parentSrc) {
		fam := lastFam
		if fam == "" {
			fam = "agent-final"
		}
		hyp := lastHyp
		if hyp == "" {
			hyp = "final verified draft at agent loop exit"
		}
		snap := loopSnapshot{
			iter:         promotions,
			parentID:     parentID,
			parentSource: parentSrc,
			rec:          ActionRecommendation{ParentID: parentID, Family: fam, TargetCases: r.cfg.Cases},
		}
		out := r.evalProposal(ctx, evalRequest{
			snap: snap,
			prop: ProposalResponse{
				CandidateSource: draftSrc,
				Family:          fam,
				Hypothesis:      hyp,
				EvidenceRefs:    lastRefs,
				AutofixCount:    lastAutofixCount,
				precheckedDraft: true,
			},
		})
		if out.err != nil {
			return out.err
		}
		promotions++
		r.sum.IterationsRun = promotions
	}
	return nil
}

func (r *optimizeRun) initialAgentParent() (string, string) {
	r.mu.Lock()
	best := r.arch.Best()
	r.mu.Unlock()
	if best != nil && best.ID != "root" && best.Valid {
		if src, ok := r.measuredSource(best); ok {
			return best.ID, src
		}
	}
	return "root", string(r.ctrlRaw)
}

func (r *optimizeRun) buildAgentEpochBrief(epoch int, activeParentID, activeParentSrc, reason string) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "## Agent Search Epoch %d (%s)\n", epoch, reason)
	fmt.Fprintf(&sb, "- Active checked-out parent: `%s` (use `checkout_parent` to switch to any archived or staged node)\n", activeParentID)
	fmt.Fprintf(&sb, "- Promotion budget: `%d` T2 promotions (already used: `%d`)\n", maxInt(1, r.cfg.Budget), r.sum.IterationsRun)

	r.mu.Lock()
	ps := r.arch.PortfolioSummary(r.baselineUs)
	nodes := make([]Candidate, 0, len(r.arch.All))
	for _, c := range r.arch.All {
		if c != nil {
			nodes = append(nodes, *c)
		}
	}
	fails := append([]string(nil), r.failureDigests...)
	hint := ""
	if r.lh != nil {
		hint = r.lh.ActiveHint()
	}
	r.mu.Unlock()

	if ps.BaselineTotalUs > 0 {
		fmt.Fprintf(&sb, "- Portfolio state: baseline=`%.2fus`, best_single=`%.2fus`, specialist_portfolio=`%.2fus` (`%.3fx`), lagging_cases=`%v`\n",
			ps.BaselineTotalUs, ps.BestSingleTotalUs, ps.PortfolioTotalUs, ps.PortfolioSpeedup, ps.LaggingCases)
	}
	sb.WriteString("\n### Lineage Archive\n")
	limit := min(12, len(nodes))
	for i := len(nodes) - limit; i < len(nodes); i++ {
		n := nodes[i]
		fmt.Fprintf(&sb, "- `%s` (parent=`%s`, family=`%s`, valid=`%v`, verdict=`%s`): vs_root=`%+.2f%%`, vs_parent=`%+.2f%%`, regs=%d, smem=%dB\n",
			n.ID, n.ParentID, n.Family, n.Valid, n.Verdict, n.SpeedupPct, n.ParentDeltaPct, n.RegsPerThread, n.SMemBytes)
	}
	if len(fails) > 0 {
		sb.WriteString("\n### Recent Refuted / Blocked Attempts\n")
		for _, f := range fails {
			fmt.Fprintf(&sb, "- %s\n", f)
		}
	}
	if strings.TrimSpace(hint) != "" {
		sb.WriteString("\n### Recalled Experience\n")
		sb.WriteString(strings.TrimSpace(hint) + "\n")
	}
	srcPreview := patch.FormatFocusedSource(activeParentSrc, maxInt(16000, r.cfg.MaxSourcePromptBytes), nil)
	fmt.Fprintf(&sb, "\n### Active Parent Source (`%s`)\n```\n%s\n```\n", activeParentID, srcPreview)
	return sb.String()
}

type agentToolHooks struct {
	activeParentID func() string
	checkout       func(id, src string)
	currentDraft   func() (parentID, parentSrc, draftSrc string)
	setDraft       func(src string)
	nextSweepID    func() string
	promote        func(ctx context.Context, mech, hyp string, refs []string, stageStone bool) (map[string]any, error)
	finish         func()
}

func (r *optimizeRun) registerAgentControlTools(reg *tools.Registry, hooks agentToolHooks) {
	reg.Register(tools.ToolDef{
		Name:        "list_archive",
		Description: "List all archived lineage nodes (including valid winners, regressions, and staged structural stepping-stones) with speedups, static resources, and lagging cases.",
		Parameters: map[string]any{
			"type":       "object",
			"properties": map[string]any{},
		},
	}, func(_ context.Context, _ json.RawMessage) (any, error) {
		r.mu.Lock()
		defer r.mu.Unlock()
		active := hooks.activeParentID()
		var rows []map[string]any
		for _, c := range r.arch.All {
			if c == nil {
				continue
			}
			rows = append(rows, map[string]any{
				"id":                  c.ID,
				"parent_id":           c.ParentID,
				"family":              c.Family,
				"verdict":             c.Verdict,
				"valid":               c.Valid,
				"gain_vs_root_pct":    round3(c.SpeedupPct),
				"delta_vs_parent_pct": round3(c.ParentDeltaPct),
				"regs_per_thread":     c.RegsPerThread,
				"smem_bytes":          c.SMemBytes,
				"is_active_parent":    c.ID == active,
			})
		}
		ps := r.arch.PortfolioSummary(r.baselineUs)
		return map[string]any{
			"active_parent_id":  active,
			"nodes":             rows,
			"lagging_cases":     ps.LaggingCases,
			"portfolio_speedup": round3(ps.PortfolioSpeedup),
		}, nil
	})

	reg.Register(tools.ToolDef{
		Name:        "checkout_parent",
		Description: "Switch the active working buffer and parent baseline to any archived node ID (e.g., 'root', an elite winner, or a staged structural stepping-stone).",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"node_id": map[string]any{"type": "string", "description": "Node ID from list_archive to branch from."},
			},
			"required": []string{"node_id"},
		},
	}, func(_ context.Context, raw json.RawMessage) (any, error) {
		var args struct {
			NodeID string `json:"node_id"`
		}
		if err := json.Unmarshal(raw, &args); err != nil {
			return nil, err
		}
		id := strings.TrimSpace(args.NodeID)
		r.mu.Lock()
		node := r.arch.byID[id]
		r.mu.Unlock()
		if node == nil {
			return map[string]any{"ok": false, "error": fmt.Sprintf("unknown archive node %q; call list_archive first", id)}, nil
		}
		src, ok := r.measuredSource(node)
		if !ok {
			return map[string]any{"ok": false, "error": fmt.Sprintf("source for node %q is unavailable", id)}, nil
		}
		hooks.checkout(node.ID, src)
		return map[string]any{
			"ok":               true,
			"active_parent_id": node.ID,
			"gain_vs_root_pct": round3(node.SpeedupPct),
			"lines":            strings.Count(src, "\n") + 1,
		}, nil
	})

	reg.Register(tools.ToolDef{
		Name:        "sweep_knobs",
		Description: "Run a zero-LLM multi-fidelity parameter sweep on the active draft over discrete `#define`, `constexpr`, `{{KEY}}`, or `KARSI_PARAM` knobs, and adopt the fastest valid assignment.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"params":     map[string]any{"type": "object", "description": "Map of knob name -> array of candidate string values."},
				"strategy":   map[string]any{"type": "string", "enum": []string{"coordinate", "surrogate", "eagle", "grid", "random"}},
				"max_trials": map[string]any{"type": "integer", "default": 8},
			},
			"required": []string{"params"},
		},
	}, func(sctx context.Context, raw json.RawMessage) (any, error) {
		var space TuneSpace
		if err := json.Unmarshal(raw, &space); err != nil {
			return nil, err
		}
		if len(space.Params) == 0 {
			return map[string]any{"ok": false, "error": "params must be non-empty"}, nil
		}
		if why := r.checkTuneParams(space); why != "" {
			return map[string]any{"ok": false, "error": why}, nil
		}
		if space.Strategy == "" {
			space.Strategy = "coordinate"
		}
		if space.MaxTrials <= 0 {
			space.MaxTrials = 8
		}
		_, _, draft := hooks.currentDraft()
		if !r.cfg.SkipT0 && r.cfg.Verifier != nil {
			lres := tools.LintAndCheckPatch(r.cfg.Verifier, tools.LintPatchRequest{
				ParentSource:      string(r.ctrlRaw),
				ProtectBase:       string(r.ctrlRaw),
				FilePath:          "candidate" + r.ext,
				CandidateSource:   draft,
				AllowWholeFile:    true,
				ProtectedPatterns: r.cfg.ProtectedPatterns,
				Policy:            r.cfg.LintPolicy,
				ArchSpec:          r.cfg.ArchSpec,
				EvolvedRules:      r.evolvedRules,
			})
			if !lres.OK {
				return map[string]any{"ok": false, "error": "active draft fails T0 lint/protected check; fix before sweeping", "lint": lres.ToolSummary()}, nil
			}
		}
		sweepID := hooks.nextSweepID()
		tmplPath := filepath.Join(r.outDir, sweepID+r.ext)
		if err := os.WriteFile(tmplPath, []byte(draft), 0o644); err != nil {
			return nil, err
		}
		t0 := time.Now()
		tr, err := RunAutotune(r.tuneConfig(sctx, tmplPath, space, sweepID))
		r.mu.Lock()
		r.totalEvalMs += time.Since(t0).Milliseconds()
		r.mu.Unlock()
		if err != nil {
			return map[string]any{"ok": false, "error": err.Error()}, nil
		}
		r.countSweep(tr)
		r.sum.Telemetry.AutotuneTrials += tr.TrialsRun
		r.sum.Telemetry.ZeroLLMEvals += tr.TrialsRun
		r.sum.Telemetry.CandidatesEvaluated += tr.TrialsRun
		adopted := false
		if tr.BestCandPath != "" {
			if bb, rerr := os.ReadFile(tr.BestCandPath); rerr == nil && len(bb) > 0 {
				hooks.setDraft(string(bb))
				adopted = true
			}
		}
		return map[string]any{
			"ok":            true,
			"trials_run":    tr.TrialsRun,
			"best_gain_pct": round3(tr.BestGain),
			"best_params":   tr.BestParams,
			"adopted_draft": adopted,
		}, nil
	})

	reg.Register(tools.ToolDef{
		Name:        "promote_candidate",
		Description: "Run full T1+T2 paired evaluation on the active draft to record a white-box attributed lineage node in the Archive (or stage a near-miss structural stepping-stone).",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"mechanism_tag":        map[string]any{"type": "string", "description": "Required mechanism family tag (e.g. fusion, split-kv, tiling-smem, load-width, register-pressure)."},
				"hypothesis":           map[string]any{"type": "string", "description": "Required falsifiable causal hypothesis explaining why this change improves over active_parent_id."},
				"evidence_refs":        map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Cited KB card IDs, playbook bullet IDs (pb-*), profiler stall codes, or lagging case IDs."},
				"stage_stepping_stone": map[string]any{"type": "boolean", "description": "When true, preserve a valid near-miss structural refactor (within staging regression tolerance) as a branchable stepping-stone."},
			},
			"required": []string{"mechanism_tag", "hypothesis"},
		},
	}, func(pctx context.Context, raw json.RawMessage) (any, error) {
		var args struct {
			MechanismTag       string   `json:"mechanism_tag"`
			Hypothesis         string   `json:"hypothesis"`
			EvidenceRefs       []string `json:"evidence_refs"`
			StageSteppingStone bool     `json:"stage_stepping_stone"`
		}
		if err := json.Unmarshal(raw, &args); err != nil {
			return nil, err
		}
		mech := strings.TrimSpace(args.MechanismTag)
		hyp := strings.TrimSpace(args.Hypothesis)
		if mech == "" || hyp == "" {
			return map[string]any{
				"ok":    false,
				"error": "white-box attribution required: both mechanism_tag and hypothesis must be non-empty",
			}, nil
		}
		pid, psrc, draft := hooks.currentDraft()
		if CanonicalCodeHash(draft) == CanonicalCodeHash(psrc) {
			return map[string]any{
				"ok":    false,
				"error": fmt.Sprintf("active draft is identical to parent %q; edit via lint_and_check_patch before promoting", pid),
			}, nil
		}
		return hooks.promote(pctx, mech, hyp, args.EvidenceRefs, args.StageSteppingStone)
	})

	reg.Register(tools.ToolDef{
		Name:        "finish_search",
		Description: "Conclude exploration once target speedup/SOL is reached or remaining hypotheses are exhausted; triggers isolated confirmChampion ABBA re-test.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"summary": map[string]any{"type": "string"},
			},
		},
	}, func(_ context.Context, _ json.RawMessage) (any, error) {
		hooks.finish()
		return map[string]any{"ok": true, "status": "finishing_to_confirm_champion"}, nil
	})
}
