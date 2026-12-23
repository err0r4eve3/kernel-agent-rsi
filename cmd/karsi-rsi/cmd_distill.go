package main

import (
	"context"
	"flag"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
)

func cmdDistill(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("distill", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	scope := fs.String("scope", "", "playbook scope (defaults to campaign)")
	vendor := fs.String("vendor", "", "GPU vendor tag (e.g. amd, nvidia, maca)")
	arch := fs.String("arch", "", "target architecture tag (e.g. gfx1100, c600)")
	waveMode := fs.String("wave-mode", "", "wave mode (wave32|wave64|warp128)")
	dsl := fs.String("dsl", "triton", "DSL tag (triton|hip|cuda)")
	compiler := fs.String("compiler", "", "active compiler version for lineage drift checks")
	sdkVer := fs.String("sdk-version", "", "active SDK/ROCm/CUDA version")
	outDir := fs.String("out-dir", "", "output directory for admitted JSON KB cards")
	baseURL := fs.String("base-url", "", "optional OpenAI-compatible base URL (routes through L2 internal/gateway)")
	model := fs.String("model", "", "model name when --base-url is set")
	apiKeyEnv := fs.String("api-key-env", "OPENAI_API_KEY", "env var holding API key")
	allowNoKey := fs.Bool("allow-no-api-key", false, "allow calling local endpoints without an API key")
	dryRun := fs.Bool("dry-run", false, "evaluate without writing cards or updating playbook counters")
	detOnly := fs.Bool("deterministic-only", false, "force zero-LLM deterministic distillation")
	maxLDS := fs.Int64("max-lds-bytes", 65536, "dynamic per-workgroup LDS/shared-memory limit for anti-strategy gate")
	reqBoundary := fs.Bool("require-boundary", false, "reject candidate cards lacking an explicit >=10-char boundary counter-condition")
	maxTraj := fs.Int("max-trajectories", 0, "optional cap on trajectories processed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()

	var caller datarsi.DistillCaller
	if !*detOnly && strings.TrimSpace(*baseURL) != "" && strings.TrimSpace(*model) != "" {
		temp := 0.1
		guided := true
		respJSON := true
		client := gateway.NewLLMClient(map[string]gateway.RoleProfile{
			"distiller": {
				Name:               "distiller",
				BaseURL:            strings.TrimSpace(*baseURL),
				Model:              strings.TrimSpace(*model),
				APIKeyEnv:          strings.TrimSpace(*apiKeyEnv),
				AllowNoAPIKey:      *allowNoKey,
				ThinkingDialect:    gateway.DialectAuto,
				ThinkingMode:       gateway.ThinkingOff,
				MaxTokens:          2048,
				Temperature:        &temp,
				ResponseFormatJSON: respJSON,
				GuidedJSON:         guided,
				Concurrency:        2,
			},
		})
		caller = func(cctx context.Context, sysPrompt, userPrompt string, schema map[string]any) (string, error) {
			resp, cerr := client.Chat(cctx, gateway.ChatRequest{
				Role: "distiller",
				Messages: []gateway.Message{
					{Role: "system", Content: sysPrompt},
					{Role: "user", Content: userPrompt},
				},
				Temperature:        &temp,
				ResponseFormatJSON: &respJSON,
				GuidedJSON:         &guided,
				ResponseSchema:     schema,
			})
			if cerr != nil {
				return "", cerr
			}
			if strings.TrimSpace(resp.Content) == "" {
				return "", fmt.Errorf("distiller returned empty content")
			}
			return resp.Content, nil
		}
	}

	rep, err := datarsi.DistillCampaign(ctx, db, datarsi.DistillConfig{
		CampaignID: *campaignID,
		Scope:      *scope,
		Hardware: datarsi.HardwareContext{
			Vendor:     *vendor,
			Arch:       *arch,
			WaveMode:   *waveMode,
			DSL:        *dsl,
			Compiler:   *compiler,
			SDKVersion: *sdkVer,
		},
		Limits: rsi.HardwareLimits{
			MaxLDSBytes:     *maxLDS,
			RequireBoundary: *reqBoundary,
		},
		OutDir:          *outDir,
		DryRun:          *dryRun,
		MaxTrajectories: *maxTraj,
	}, caller)
	if err != nil {
		return err
	}
	return printJSON(rep)
}
