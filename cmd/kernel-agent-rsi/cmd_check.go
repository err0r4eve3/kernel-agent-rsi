package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func cmdSelftest() error {
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	res, err := c.Selftest()
	if err != nil {
		return err
	}
	return printJSON(res)
}

func cmdLeakCheck(args []string) error {
	// Accept flags either before or after positional [path] (e.g. `leak-check . --patterns-file f`).
	var flagArgs, posArgs []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--patterns-file" && i+1 < len(args) {
			flagArgs = append(flagArgs, a, args[i+1])
			i++
		} else if strings.HasPrefix(a, "--patterns-file=") || a == "--selftest" || strings.HasPrefix(a, "--selftest=") {
			flagArgs = append(flagArgs, a)
		} else if strings.HasPrefix(a, "-") {
			flagArgs = append(flagArgs, a)
		} else {
			posArgs = append(posArgs, a)
		}
	}
	fs := flag.NewFlagSet("leak-check", flag.ExitOnError)
	patternsFile := fs.String("patterns-file", "", "optional regex patterns file")
	selftest := fs.Bool("selftest", false, "run leak scanner self-test")
	_ = fs.Parse(flagArgs)

	target := "."
	if len(posArgs) > 0 {
		target = posArgs[0]
	} else if fs.NArg() > 0 {
		target = fs.Arg(0)
	}
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	rep, err := c.LeakCheck(target, *patternsFile, *selftest)
	if err != nil {
		return err
	}
	if err := printJSON(rep); err != nil {
		return err
	}
	if !rep.Passed {
		os.Exit(1)
	}
	return nil
}

func cmdLint(args []string) error {
	if len(args) < 2 {
		return fmt.Errorf("usage: lint <kernel|memory|ledger> <file>")
	}
	domain, file := args[0], args[1]
	b, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	var rep verify.LintReport
	switch domain {
	case "kernel":
		rep, err = c.LintKernel(string(b), nil)
	case "memory":
		rep, err = c.LintMemory(string(b), verify.MemoryLintConfig{})
	case "ledger":
		rep, err = c.LintLedger(string(b), 40, 64)
	default:
		return fmt.Errorf("unknown lint domain %q", domain)
	}
	if err != nil {
		return err
	}
	if err := printJSON(rep); err != nil {
		return err
	}
	if !rep.Passed {
		os.Exit(1)
	}
	return nil
}

func cmdDiag(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: diag <ptxas|sanitizer|compiler|resource-diff|numerical|ir|ir-diff> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("diag "+sub, flag.ExitOnError)
	file := fs.String("file", "", "compiler, sanitizer, IR, or check log path")
	ctrlFile := fs.String("control-file", "", "control/parent IR file path (for ir-diff)")
	irFormat := fs.String("format", "auto", "IR format hint: auto|ptx|llvm|ttgir|amdgcn|sass|riscv-v (for diag ir|ir-diff)")
	irFamily := fs.String("family", "", "intended transformation family (for diag ir-diff)")
	ctrlLog := fs.String("control-log", "", "control compiler log path (for resource-diff)")
	candLog := fs.String("candidate-log", "", "candidate compiler log path (for resource-diff)")
	archSpecPath := fs.String("arch-spec", "", "optional arch-spec JSON path (for resource-diff)")
	threads := fs.Uint64("threads", 0, "optional threads_per_block (for resource-diff occupancy)")
	gridCTAs := fs.Uint64("grid-ctas", 0, "optional grid_ctas (for resource-diff)")
	warpSize := fs.Uint64("warp-size", 0, "optional target warp size (for numerical diag)")
	_ = fs.Parse(args[1:])

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()

	if sub == "resource-diff" {
		if *ctrlLog == "" || *candLog == "" {
			return fmt.Errorf("--control-log and --candidate-log are required for diag resource-diff")
		}
		cb, err := os.ReadFile(*ctrlLog)
		if err != nil {
			return err
		}
		nb, err := os.ReadFile(*candLog)
		if err != nil {
			return err
		}
		var arch *verify.ArchSpec
		if *archSpecPath != "" {
			ab, err := os.ReadFile(*archSpecPath)
			if err != nil {
				return err
			}
			var spec verify.ArchSpec
			if err := json.Unmarshal(ab, &spec); err != nil {
				return err
			}
			arch = &spec
		}
		var tpbPtr, gridPtr *uint64
		if *threads > 0 {
			tpbPtr = threads
		}
		if *gridCTAs > 0 {
			gridPtr = gridCTAs
		}
		rep, err := c.DiffCompilerResources(string(cb), string(nb), arch, tpbPtr, gridPtr)
		if err != nil {
			return err
		}
		return printJSON(rep)
	}

	if *file == "" {
		return fmt.Errorf("--file is required")
	}
	raw, err := os.ReadFile(*file)
	if err != nil {
		return err
	}
	switch sub {
	case "ptxas":
		rep, err := c.ParsePtxas(string(raw))
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "sanitizer":
		rep, err := c.ParseSanitizer(string(raw))
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "compiler":
		rep, err := c.ParseCompilerDiag(string(raw), 8)
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "numerical":
		var wp *uint64
		if *warpSize > 0 {
			wp = warpSize
		}
		rep, err := c.DiagnoseNumerical(verify.NumericalDiagRequest{
			CheckStderr:    string(raw),
			TargetWarpSize: wp,
		})
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "ir":
		rep, err := c.DiagnoseIR(string(raw), *irFormat)
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "ir-diff":
		if *ctrlFile == "" {
			return fmt.Errorf("--control-file is required for diag ir-diff")
		}
		cb, err := os.ReadFile(*ctrlFile)
		if err != nil {
			return err
		}
		rep, err := c.DiffLoweredIR(string(cb), string(raw), *irFormat, *irFamily)
		if err != nil {
			return err
		}
		return printJSON(rep)
	default:
		return fmt.Errorf("unknown diag subcommand %q", sub)
	}
}
