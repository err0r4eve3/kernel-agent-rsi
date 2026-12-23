package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// cmdReplay judges recorded screens again under several promotion policies, without a GPU.
func cmdReplay(args []string) error {
	fs := flag.NewFlagSet("replay", flag.ExitOnError)
	var files stringListFlag
	fs.Var(&files, "recording", "recording.jsonl of a run, or paired.json of one screen (repeatable)")
	policyFile := fs.String("policies", "", "optional JSON array of policies (default: strict and guardrail)")
	_ = fs.Parse(args)
	if len(files) == 0 {
		return fmt.Errorf("--recording is required")
	}
	policies := funnel.DefaultReplayPolicies()
	if *policyFile != "" {
		b, err := os.ReadFile(*policyFile)
		if err != nil {
			return err
		}
		policies = nil
		if err := json.Unmarshal(b, &policies); err != nil {
			return fmt.Errorf("invalid --policies JSON: %w", err)
		}
	}
	var records []funnel.ScreenRecord
	for _, path := range files {
		recs, err := funnel.LoadRecording(path)
		if err != nil {
			return err
		}
		records = append(records, recs...)
	}
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	rep, err := funnel.Replay(c, records, policies)
	if err != nil {
		return err
	}
	return printJSON(rep)
}
