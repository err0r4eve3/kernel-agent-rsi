package main

import (
	"flag"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

func cmdExplain(args []string) error {
	fs := flag.NewFlagSet("explain", flag.ContinueOnError)
	runDir := fs.String("run-dir", "", "optimize output directory containing attribution.jsonl and optimize-summary.json")
	asJSON := fs.Bool("json", false, "emit structured JSON instead of Markdown")
	if err := fs.Parse(args); err != nil {
		return err
	}
	dir := strings.TrimSpace(*runDir)
	if dir == "" && fs.NArg() > 0 {
		dir = strings.TrimSpace(fs.Arg(0))
	}
	if dir == "" {
		return fmt.Errorf("usage: karsi-ctl explain --run-dir <dir> [--json]")
	}
	rep, err := search.ExplainRunDir(dir)
	if err != nil {
		return err
	}
	if *asJSON {
		return printJSON(rep)
	}
	fmt.Print(rep.Markdown())
	return nil
}
