package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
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

func isHelpArg(s string) bool {
	switch s {
	case "-h", "--help", "help":
		return true
	default:
		return false
	}
}

func cmdLint(args []string) error {
	for _, a := range args {
		if isHelpArg(a) {
			fmt.Println("usage: lint <kernel|memory|ledger|kb|retro> <file-or-dir>")
			return nil
		}
	}
	if len(args) < 2 {
		return fmt.Errorf("usage: lint <kernel|memory|ledger|kb|retro> <file-or-dir>")
	}
	sub, target := args[0], args[1]
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()

	if (sub == "kb" || sub == "retro") && func() bool {
		fi, serr := os.Stat(target)
		return serr == nil && fi.IsDir()
	}() {
		var files []string
		err := filepath.WalkDir(target, func(p string, d fs.DirEntry, werr error) error {
			if werr != nil || d.IsDir() {
				return werr
			}
			base := d.Name()
			if sub == "kb" {
				if kb.IsCardFile(d) {
					files = append(files, p)
				}
				return nil
			}
			if strings.HasPrefix(base, ".") {
				return nil
			}
			if strings.EqualFold(base, "NOTICE.md") || strings.EqualFold(base, "index.json") {
				return nil
			}
			ext := strings.ToLower(filepath.Ext(base))
			if ext == ".json" || ext == ".md" {
				files = append(files, p)
			}
			return nil
		})
		if err != nil {
			return err
		}
		sort.Strings(files)
		type fileEntry struct {
			File         string            `json:"file"`
			Passed       bool              `json:"passed"`
			ErrorCount   int               `json:"error_count"`
			WarningCount int               `json:"warning_count"`
			Report       verify.LintReport `json:"report"`
		}
		summary := struct {
			Domain       string      `json:"domain"`
			ScannedFiles int         `json:"scanned_files"`
			Passed       bool        `json:"passed"`
			ErrorCount   int         `json:"error_count"`
			WarningCount int         `json:"warning_count"`
			Files        []fileEntry `json:"files"`
		}{Domain: sub, ScannedFiles: len(files), Passed: true}
		for _, fp := range files {
			b, rerr := os.ReadFile(fp)
			if rerr != nil {
				return rerr
			}
			var rep verify.LintReport
			if sub == "kb" {
				rep, rerr = c.LintKB(string(b), verify.KbLintConfig{})
			} else {
				rep, rerr = c.LintRetro(string(b), verify.RetroLintConfig{})
			}
			if rerr != nil {
				return rerr
			}
			if !rep.Passed {
				summary.Passed = false
			}
			summary.ErrorCount += rep.ErrorCount
			summary.WarningCount += rep.WarningCount
			summary.Files = append(summary.Files, fileEntry{
				File: fp, Passed: rep.Passed, ErrorCount: rep.ErrorCount, WarningCount: rep.WarningCount, Report: rep,
			})
		}
		if err := printJSON(summary); err != nil {
			return err
		}
		if !summary.Passed {
			os.Exit(1)
		}
		return nil
	}

	cctx, hasCamp, err := resolveCLIActiveCampaign()
	if err != nil {
		return err
	}
	content, err := readCLILintTarget(cctx, sub, target)
	if err != nil {
		observeCLIError(cctx, hasCamp, "lint", err)
		return err
	}
	var rep verify.LintReport
	switch sub {
	case "kernel":
		rep, err = harness.LintKernelWithRules(c, content, cctx.scope.LintPolicy, cctx.scope.ArchSpec, activeCLIVerifierRules(cctx, hasCamp))
	case "memory":
		cfg := verify.MemoryLintConfig{}
		if hasCamp && cctx.scope.MemoryRoot != "" && !store.IsDisabledPath(cctx.scope.MemoryRoot) {
			st, merr := memory.Open(cctx.scope.MemoryRoot, c)
			if merr != nil {
				return fmt.Errorf("open the memory of the campaign to check the sources: %w", merr)
			}
			ids, ierr := st.KnownEpisodeIDs()
			_ = st.Close()
			if ierr != nil {
				return fmt.Errorf("read the episodes to check the sources: %w", ierr)
			}
			cfg.KnownEpisodeIDs = ids
			cfg.CheckKnownEpisodes = true
		}
		rep, err = c.LintMemory(content, cfg)
	case "ledger":
		rep, err = c.LintLedger(content, 40, 64)
	case "kb":
		rep, err = c.LintKB(content, verify.KbLintConfig{})
	case "retro":
		rep, err = c.LintRetro(content, verify.RetroLintConfig{})
	default:
		return fmt.Errorf("unknown lint domain %q", sub)
	}
	if err != nil {
		observeCLIError(cctx, hasCamp, "lint", err)
		return err
	}
	observeCLIRead(cctx, hasCamp, "lint", map[string]any{"domain": sub, "path": target}, rep)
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
	if isHelpArg(args[0]) {
		fmt.Println("usage: diag <ptxas|sanitizer|compiler|resource-diff|numerical|ir|ir-diff> [flags]")
		return nil
	}
	sub := args[0]
	fs := flag.NewFlagSet("diag "+sub, flag.ExitOnError)
	file := fs.String("file", "", "compiler, sanitizer, IR, or check log path")
	ctrlFile := fs.String("control-file", "", "control/parent IR file path (for ir-diff)")
	irFormat := fs.String("format", "auto", "IR format hint: auto|ptx|llvm|ttgir|amdgcn|sass|maca_asm|riscv-v (for diag ir|ir-diff)")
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
	cctx, hasCamp, err := resolveCLIActiveCampaign()
	if err != nil {
		return err
	}

	if sub == "resource-diff" {
		ctrlTarget, candTarget := strings.TrimSpace(*ctrlLog), strings.TrimSpace(*candLog)
		if ctrlTarget == "" && hasCamp {
			ctrlTarget = "root"
		}
		if ctrlTarget == "" || candTarget == "" {
			return fmt.Errorf("--control-log and --candidate-log are required for diag resource-diff")
		}
		cb, cerr := readCLICompileLogInput(cctx, ctrlTarget)
		nb, nerr := readCLICompileLogInput(cctx, candTarget)
		if err := firstNonNilErr(cerr, nerr); err != nil {
			observeCLIError(cctx, hasCamp, "diag_resource_diff", err)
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
		} else if hasCamp {
			arch = cctx.scope.ArchSpec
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
			observeCLIError(cctx, hasCamp, "diag_resource_diff", err)
			return err
		}
		observeCLIRead(cctx, hasCamp, "diag_resource_diff", map[string]any{"path": *candLog}, rep)
		return printJSON(rep)
	}

	if *file == "" {
		return fmt.Errorf("--file is required")
	}
	raw, err := readCLIDiagInput(cctx, hasCamp, sub, *file)
	if err != nil {
		return err
	}
	switch sub {
	case "ptxas":
		rep, err := c.ParsePtxas(string(raw))
		if err != nil {
			observeCLIError(cctx, hasCamp, "diag_ptxas", err)
			return err
		}
		observeCLIRead(cctx, hasCamp, "diag_ptxas", map[string]any{"path": *file}, rep)
		return printJSON(rep)
	case "sanitizer":
		rep, err := c.ParseSanitizer(string(raw))
		if err != nil {
			observeCLIError(cctx, hasCamp, "diag_sanitizer", err)
			return err
		}
		observeCLIRead(cctx, hasCamp, "diag_sanitizer", map[string]any{"path": *file}, rep)
		return printJSON(rep)
	case "compiler":
		rep, err := c.ParseCompilerDiag(string(raw), 8)
		if err != nil {
			observeCLIError(cctx, hasCamp, "diag_compiler", err)
			return err
		}
		observeCLIRead(cctx, hasCamp, "diag_compiler", map[string]any{"path": *file}, rep)
		return printJSON(rep)
	case "numerical":
		var wp *uint64
		if *warpSize > 0 {
			wp = warpSize
		} else if hasCamp && cctx.scope.ArchSpec != nil && cctx.scope.ArchSpec.WarpSize != nil && *cctx.scope.ArchSpec.WarpSize > 0 {
			w := *cctx.scope.ArchSpec.WarpSize
			wp = &w
		}
		rep, err := c.DiagnoseNumerical(verify.NumericalDiagRequest{
			CheckStderr:    string(raw),
			TargetWarpSize: wp,
		})
		if err != nil {
			observeCLIError(cctx, hasCamp, "diag_numerical", err)
			return err
		}
		observeCLIRead(cctx, hasCamp, "diag_numerical", map[string]any{"path": *file}, rep)
		return printJSON(rep)
	case "ir":
		rep, err := c.DiagnoseIR(string(raw), *irFormat)
		if err != nil {
			observeCLIError(cctx, hasCamp, "diag_ir", err)
			return err
		}
		observeCLIRead(cctx, hasCamp, "diag_ir", map[string]any{"path": *file, "format": *irFormat}, rep)
		return printJSON(rep)
	case "ir-diff":
		if *ctrlFile == "" {
			return fmt.Errorf("--control-file is required for diag ir-diff")
		}
		cb, err := readCLIDiagInput(cctx, hasCamp, "ir-diff", *ctrlFile)
		if err != nil {
			return err
		}
		rep, err := c.DiffLoweredIR(string(cb), string(raw), *irFormat, *irFamily)
		if err != nil {
			observeCLIError(cctx, hasCamp, "diag_ir", err)
			return err
		}
		observeCLIRead(cctx, hasCamp, "diag_ir", map[string]any{"path": *file, "format": *irFormat}, rep)
		return printJSON(rep)
	default:
		return fmt.Errorf("unknown diag subcommand %q", sub)
	}
}
