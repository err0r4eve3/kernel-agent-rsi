package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func (l *agentLauncher) gatewayAuditPath() string {
	return store.GatewayAuditPath(filepath.Join(l.service.Root, l.campaign), l.workerID)
}

func (l *agentLauncher) gatewayRouteStatePath() string {
	widStr := ""
	if l.workerID > 0 {
		widStr = strconv.Itoa(l.workerID)
	}
	return search.WorkerRouteStatePath(filepath.Join(l.service.Root, l.campaign), widStr)
}

func (l *agentLauncher) startModelSwitchProxy(ctx context.Context) (*gateway.Gateway, []string, error) {
	rawUp := strings.TrimSpace(l.proxyUpstream)
	if rawUp == "" || l.service == nil || l.campaign == "" {
		return nil, nil, nil
	}
	u, err := url.Parse(rawUp)
	if err != nil || u.Host == "" {
		return nil, nil, fmt.Errorf("invalid --proxy-upstream %q", rawUp)
	}
	host := u.Hostname()
	logicalHost := host
	if net.ParseIP(host) != nil || strings.EqualFold(host, "localhost") {
		logicalHost = "model-switch.karsi.internal"
	}
	var injs []gateway.HeaderInjection
	switch l.agent {
	case "claude":
		if k := strings.TrimSpace(os.Getenv("ANTHROPIC_API_KEY")); k != "" {
			injs = append(injs, gateway.HeaderInjection{Header: "x-api-key", SecretValue: k})
		}
		if k := strings.TrimSpace(os.Getenv("ANTHROPIC_AUTH_TOKEN")); k != "" {
			injs = append(injs, gateway.HeaderInjection{Header: "Authorization", Prefix: "Bearer ", SecretValue: k})
		}
	case "codex":
		if k := strings.TrimSpace(os.Getenv("OPENAI_API_KEY")); k != "" {
			injs = append(injs, gateway.HeaderInjection{Header: "Authorization", Prefix: "Bearer ", SecretValue: k})
		}
	}
	rolloverCheck := new(atomic.Pointer[func(context.Context) bool])
	l.rolloverCheck = rolloverCheck
	deadline, _ := l.currentWallDeadline(ctx)
	gw, err := gateway.Start(gateway.Config{
		Deadline: deadline,
		ShouldHandoverOnGeneration: func(hctx context.Context) bool {
			if fn := rolloverCheck.Load(); fn != nil {
				return (*fn)(hctx)
			}
			return false
		},
		Rules: []gateway.EgressRule{{
			Hostnames:      []string{logicalHost},
			Upstream:       rawUp,
			AllowHTTP:      u.Scheme == "http",
			ReplaceHeaders: injs,
		}},
		DefaultUpstream: rawUp,
		AuditLogPath:    l.gatewayAuditPath(),
		CampaignID:      l.campaign,
		ModelSwitch: func() gateway.ModelSwitchConfig {
			// Only enable gateway-level model rewriting when a two-tier fast model is configured;
			// single-model runs must preserve the agent CLI's resolved model ID (e.g. sonnet -> claude-sonnet-*).
			if strings.TrimSpace(l.fastModel) == "" {
				return gateway.ModelSwitchConfig{RouteStatePath: l.gatewayRouteStatePath()}
			}
			return gateway.ModelSwitchConfig{
				StrongModel:    l.model,
				FastModel:      l.fastModel,
				RouteStatePath: l.gatewayRouteStatePath(),
			}
		}(),
	})
	if err != nil {
		return nil, nil, err
	}
	if l.activeGatewaysMu != nil && l.activeGateways != nil {
		l.activeGatewaysMu.Lock()
		*l.activeGateways = append(*l.activeGateways, gw)
		l.activeGatewaysMu.Unlock()
	}
	var env []string
	if l.agent == "claude" {
		env = append(env, "ANTHROPIC_BASE_URL="+gw.URL())
		if strings.TrimSpace(os.Getenv("ANTHROPIC_API_KEY")) != "" {
			env = append(env, "ANTHROPIC_API_KEY="+gw.PlaceholderToken())
		}
		if strings.TrimSpace(os.Getenv("ANTHROPIC_AUTH_TOKEN")) != "" {
			env = append(env, "ANTHROPIC_AUTH_TOKEN="+gw.PlaceholderToken())
		}
	} else if l.agent == "codex" {
		env = append(env, "OPENAI_BASE_URL="+gw.URL()+"/v1")
		if strings.TrimSpace(os.Getenv("OPENAI_API_KEY")) != "" {
			env = append(env, "OPENAI_API_KEY="+gw.PlaceholderToken())
		}
	}
	return gw, env, nil
}

func (l *agentLauncher) runParallelWorkers(ctx context.Context) error {
	requested := min(maxParallelCampaignWorkers, max(1, l.workers))
	if l.service != nil {
		l.service.WarmBaselineProfile(ctx, l.campaign)
	}
	st, err := l.status(ctx)
	if err != nil {
		return err
	}
	campDir := filepath.Join(l.service.Root, l.campaign)
	var wlRep adapter.WorkloadReport
	if wb, werr := os.ReadFile(filepath.Join(campDir, "workloads.json")); werr == nil {
		_ = json.Unmarshal(wb, &wlRep)
	}
	manifest := search.BuildBucketShards(st.Cases, wlRep.Cases, requested)
	if err := search.SaveBucketShards(campDir, manifest); err != nil {
		return err
	}
	if manifest.SingleChainCapped && requested > 1 {
		fmt.Fprintf(os.Stderr, "capping --workers %d -> %d (single-chain/few-shape operator; parallel workers on one shape chain waste tokens)\n", requested, manifest.TotalWorkers)
	}
	total := manifest.TotalWorkers
	if total <= 1 {
		l.workers = 1
		single := *l
		single.workerID = 0
		return single.runSingleWorker(ctx, 1)
	}
	sessDir := filepath.Join(campDir, "sessions")
	_ = os.MkdirAll(sessDir, 0o755)
	var seq atomic.Int64
	seq.Store(int64(nextSessionIndex(sessDir, filepath.Join(sessDir, "sessions.jsonl")) - 1))

	var jmu sync.Mutex
	var wg sync.WaitGroup
	var earlyWinHit atomic.Bool
	leadDone := make(chan struct{})
	var leadOnce sync.Once
	pCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	errs := make([]error, total)
	for i := 0; i < total; i++ {
		shard := manifest.Shards[i]
		child := *l
		child.workers = 1
		child.workerID = i + 1
		child.earlyWinCancel = cancel
		child.earlyWinHit = &earlyWinHit
		child.prefixLead = i == 0
		child.prefixLeadDone = leadDone
		child.prefixLeadOnce = &leadOnce
		service := *l.service // what the launcher shows this agent counts as read by it
		service.WorkerID = strconv.Itoa(child.workerID)
		child.service = &service
		child.workspace = filepath.Join(l.workspace, fmt.Sprintf("worker-%d", i+1))
		child.bucketFocusCases = shard.Cases
		child.ownedBucketLabel = shard.Label
		child.journalMu = &jmu
		child.nextSessionSeq = &seq
		if err := os.MkdirAll(child.workspace, 0o755); err != nil {
			return err
		}
		prestageSrc := st.Parent.SourcePath
		if shard.BestSHA != "" {
			ext := filepath.Ext(st.Parent.SourcePath)
			if ext == "" {
				ext = ".py"
			}
			candShardPath := filepath.Join(campDir, "sources", shard.BestSHA+ext)
			if _, serr := os.Stat(candShardPath); serr == nil {
				prestageSrc = candShardPath
			}
		}
		prestageWorkspaceBaseline(child.workspace, prestageSrc)
		idx := i
		wg.Add(1)
		go func() {
			defer wg.Done()
			if child.workerID == 1 {
				defer leadOnce.Do(func() { close(leadDone) })
			}
			errs[idx] = child.runSingleWorker(pCtx, total)
		}()
	}
	wg.Wait()
	return errors.Join(errs...)
}

func (l *agentLauncher) runMultiStart(ctx context.Context, plan search.MultiStartPlan) (retErr error) {
	if len(plan.Campaigns) < 2 {
		return errors.New("multi-start plan needs at least 2 campaigns")
	}
	if l.maxSessions == 0 && plan.Stage1WallSeconds == 0 && plan.Stage1MaxSubmissions == nil && plan.Stage1MaxGPUSeconds == nil {
		return errors.New("this campaign has no budget, so the launcher would never stop; pass --max-sessions")
	}
	release, _, prepErr := l.service.PrepareAutonomousRun(ctx, plan.Campaigns[0], l.proxyUpstream, l.model)
	if prepErr != nil {
		return prepErr
	}
	defer func() { retErr = errors.Join(retErr, release()) }()
	children := make([]*agentLauncher, len(plan.Campaigns))
	for i, cid := range plan.Campaigns {
		child := *l
		child.campaign = cid
		child.workers = 1
		child.workerID = 0
		child.workspace = filepath.Join(l.workspace, fmt.Sprintf("start-%d", i+1))
		if i < len(plan.Structures) {
			child.structureSeed = plan.Structures[i]
		}
		if err := os.MkdirAll(child.workspace, 0o755); err != nil {
			return err
		}
		if st, serr := child.status(ctx); serr == nil {
			prestageWorkspaceBaseline(child.workspace, st.Parent.SourcePath)
		}
		children[i] = &child
	}

	var runErr error
	if plan.WinnerCampaign == "" {
		fmt.Fprintf(os.Stderr, "multi-start stage 1: launching %d parallel structure starts (stage1_wall=%ds, stage2_wall=%ds)\n",
			len(children), plan.Stage1WallSeconds, plan.Stage2WallSeconds)
		leadDone := make(chan struct{})
		var leadOnce sync.Once
		for i, ch := range children {
			ch.prefixLead = i == 0
			ch.prefixLeadDone = leadDone
			ch.prefixLeadOnce = &leadOnce
		}
		var wg sync.WaitGroup
		errs := make([]error, len(children))
		for i, ch := range children {
			idx := i
			c := ch
			wg.Add(1)
			go func() {
				defer wg.Done()
				if c.prefixLead {
					defer leadOnce.Do(func() { close(leadDone) })
				}
				errs[idx] = c.run(ctx)
			}()
		}
		wg.Wait()
		if ctx.Err() != nil {
			return fmt.Errorf("interrupted during multi-start stage 1; campaigns %v remain active", plan.Campaigns)
		}
		stage1Err := errors.Join(errs...)
		allFailed := true
		for _, e := range errs {
			if e == nil {
				allFailed = false
				break
			}
		}
		if allFailed {
			var totalProgress int64
			for _, ch := range children {
				if st, serr := ch.status(ctx); serr == nil {
					totalProgress += st.Budget.Progress()
				}
			}
			if totalProgress == 0 {
				return fmt.Errorf("multi-start stage 1 aborted: all starts failed with zero evaluations: %w", stage1Err)
			}
		}
		var serr error
		plan, serr = l.service.SettleStage1AndExtendWinner(ctx, plan)
		if serr != nil {
			return errors.Join(stage1Err, serr)
		}
		for _, st := range plan.Standings {
			tag := "ABANDONED"
			if st.Winner {
				tag = "WINNER->STAGE2"
			}
			fmt.Fprintf(os.Stderr, "multi-start stage 1 [%s] %s: eff=%.3fx score=%.3fx quick=%.3fx spills=%d evals=%d\n",
				tag, st.Campaign, st.EffectiveSpeedup, st.BestScoreSpeedup, st.BestQuickSpeedup, st.BestSpills, st.Evaluations)
		}
		runErr = stage1Err
	}

	var winner *agentLauncher
	for _, ch := range children {
		if ch.campaign == plan.WinnerCampaign {
			winner = ch
			break
		}
	}
	if winner == nil {
		return fmt.Errorf("multi-start winner %q not found in plan %v", plan.WinnerCampaign, plan.Campaigns)
	}
	winner.prefixLead = false
	winner.prefixLeadDone = nil
	winner.prefixLeadOnce = nil
	winner.structureSeed = strings.TrimSpace(winner.structureSeed + " [Stage 2 Concentrate] Keep the winning parallel layout, eliminate any remaining register spills (n_spills -> 0 via dynamic K/reduction tiling; never tl.static_range), optimize lagging shapes, and synthesize complementary specialists.")
	fmt.Fprintf(os.Stderr, "multi-start stage 2: continuing winner %s in %s (+%ds wall)\n", winner.campaign, winner.workspace, plan.Stage2WallSeconds)
	stage2Err := winner.run(ctx)
	runErr = errors.Join(runErr, stage2Err)
	if ctx.Err() != nil {
		return fmt.Errorf("interrupted during multi-start stage 2; winner %s is still active", winner.campaign)
	}
	st, err := winner.status(ctx)
	if err != nil {
		return errors.Join(runErr, err)
	}
	if st.State == "active" && !st.Budget.Spent() {
		fmt.Fprintf(os.Stderr, "multi-start winner %s is still active: run again to continue or campaign finish to close\n", winner.campaign)
		return runErr
	}
	return l.finishUnattended(ctx, winner.campaign, runErr, release)
}

var modelResponseStreamMarkers = [][]byte{
	[]byte(`"type":"assistant"`),
	[]byte(`"type": "assistant"`),
	[]byte(`"message_start"`),
	[]byte(`"content_block_start"`),
	[]byte(`"item.started"`),
	[]byte(`"item.completed"`),
	[]byte(`"turn.completed"`),
	[]byte(`"type":"result"`),
}

type prefixLeadWriter struct {
	dst             *os.File
	once            *sync.Once
	done            chan struct{}
	threshold       int
	written         int
	awaitModelEvent bool
	streamChecked   bool
	isJSONStream    bool
	tail            []byte
}

func (w *prefixLeadWriter) Write(p []byte) (int, error) {
	n, err := w.dst.Write(p)
	w.written += n
	if !w.awaitModelEvent {
		if w.written >= w.threshold {
			w.once.Do(func() { close(w.done) })
		}
		return n, err
	}
	trimmed := bytes.TrimLeft(p, " \t\r\n")
	if !w.streamChecked && len(trimmed) > 0 {
		w.streamChecked = true
		w.isJSONStream = trimmed[0] == '{'
	}
	if !w.isJSONStream {
		if w.streamChecked && w.written >= w.threshold {
			w.once.Do(func() { close(w.done) })
		}
		return n, err
	}
	buf := append(append([]byte(nil), w.tail...), p...)
	for _, marker := range modelResponseStreamMarkers {
		if bytes.Contains(buf, marker) {
			w.once.Do(func() { close(w.done) })
			w.tail = nil
			return n, err
		}
	}
	if len(buf) > 48 {
		w.tail = append(w.tail[:0], buf[len(buf)-48:]...)
	} else {
		w.tail = append(w.tail[:0], buf...)
	}
	return n, err
}
