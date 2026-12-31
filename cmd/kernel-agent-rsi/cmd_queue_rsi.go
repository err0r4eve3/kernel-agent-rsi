package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/mcp"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/runner"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func cmdQueue(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: queue <enqueue|tick|drain|status|cancel|collect|pool-status> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("queue "+sub, flag.ExitOnError)
	dir := fs.String("dir", store.QueueDir(""), "queue directory")
	id := fs.String("id", "", "job ID")
	cmdJSON := fs.String("cmd-json", "", "JSON array command")
	transport := fs.String("transport", "local", "local|ssh")
	sshHost := fs.String("ssh-host", "", "SSH host for remote transport")
	remoteDir := fs.String("remote-dir", "", "remote directory for SSH transport")
	files := map[string]string{}
	fs.Func("file", "input for enqueue as name=path, repeatable; the job finds it as name in its work directory", func(v string) error {
		name, path, ok := strings.Cut(v, "=")
		if !ok || name == "" || path == "" {
			return fmt.Errorf("want name=path, got %q", v)
		}
		files[name] = path
		return nil
	})
	var outputs []string
	fs.Func("output", "file that the job writes, repeatable; collect copies it back", func(v string) error {
		outputs = append(outputs, v)
		return nil
	})
	slotsStr := fs.String("slots", "slot-0", "comma-separated pool slot names")
	attemptDir := fs.String("attempt-dir", "", "attempt directory for collect")
	destDir := fs.String("dest-dir", "", "destination directory for collect")
	timeout := fs.Duration("timeout", 60*time.Second, "drain timeout")
	_ = fs.Parse(args[1:])

	if sub == "collect" {
		out := *destDir
		if out == "" {
			out = filepath.Join(*attemptDir, "collected")
		}
		sum, err := runner.Collect(*attemptDir, out)
		if err != nil {
			return err
		}
		return printJSON(sum)
	}
	if sub == "pool-status" {
		slots := strings.Split(*slotsStr, ",")
		pool, err := queue.OpenPool(*dir, slots)
		if err != nil {
			return err
		}
		st, err := pool.Status()
		if err != nil {
			return err
		}
		return printJSON(st)
	}

	q, err := queue.Open(*dir)
	if err != nil {
		return err
	}
	switch sub {
	case "enqueue":
		var cmd []string
		if err := json.Unmarshal([]byte(*cmdJSON), &cmd); err != nil {
			return err
		}
		job, err := q.Enqueue(queue.EnqueueRequest{
			ID:              *id,
			Command:         cmd,
			Files:           files,
			ExpectedOutputs: outputs,
			Transport:       *transport,
			SSHHost:         *sshHost,
			RemoteDir:       *remoteDir,
		})
		if err != nil {
			return err
		}
		return printJSON(job)
	case "tick":
		rep, err := q.Tick()
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "drain":
		rep, err := q.Drain(*timeout, 100*time.Millisecond)
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "status":
		rep, err := q.Status()
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "cancel":
		if err := q.Cancel(*id); err != nil {
			return err
		}
		return printJSON(map[string]any{"canceled": *id})
	default:
		return fmt.Errorf("unknown queue subcommand %q", sub)
	}
}

func cmdMCP(args []string) error {
	fs := flag.NewFlagSet("mcp", flag.ExitOnError)
	root := fs.String("root", store.MemoryDir(""), "memory store root")
	kbDir := fs.String("kb-dir", "", "read-only knowledge base directory (auto-discovers KARSI_KB_DIR, ./kb, or bundle kb/)")
	hwDir := fs.String("hw-dir", "", "public hardware profiles directory (auto-discovers KARSI_HARDWARE_DIR or hardware/profiles)")
	adapterSpec := fs.String("adapter-spec", "", "optional JSON spec path for process-isolated adapter-cmd")
	adapterCmdJSON := fs.String("adapter-cmd", "", "optional JSON array custom adapter executable")
	campaignRoot := fs.String("campaign-root", store.DefaultRoot(), "runtime root directory of campaigns (env KARSI_ROOT)")
	toolSet := fs.String("tools", "campaign", "campaign (campaign, knowledge, hardware and profile tools) or all")
	noFinish := fs.Bool("no-finish", false, "leave out campaign_finish; campaign run re-tests and closes the campaign itself")
	worker := fs.String("worker", "", "ID of the parallel agent that this server serves; campaign run sets it for each worker")
	writeCfg := fs.String("write-config", "", "upsert kernel-agent-rsi into an MCP JSON config file and exit")
	var extraRoots []string
	roots := []string{"."}
	fs.Func("allow-root", "extra directory that tool path arguments may read and write, besides the working directory (repeatable)", func(v string) error {
		if v == "" {
			return fmt.Errorf("directory is empty")
		}
		extraRoots = append(extraRoots, v)
		roots = append(roots, v)
		return nil
	})
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "Usage of mcp: mcp [flags] [CAMPAIGN]\nCAMPAIGN is the campaign that calls without a campaign ID mean, and its settings give the memory, knowledge and hardware directories.")
		fs.PrintDefaults()
	}
	_ = fs.Parse(args)
	if fs.NArg() > 1 {
		return fmt.Errorf("mcp takes one campaign ID after its flags, got %v", fs.Args())
	}
	if *toolSet != "campaign" && *toolSet != "all" {
		return fmt.Errorf("--tools must be campaign or all, not %q", *toolSet)
	}
	if *writeCfg != "" {
		return writeMCPClientConfig(fs, *writeCfg, *kbDir, *adapterSpec, *adapterCmdJSON, *toolSet, *noFinish, extraRoots)
	}
	campaigns, err := newCampaignService(*campaignRoot, campaignJudge{adapterSpec: *adapterSpec, adapterCmdJSON: *adapterCmdJSON, kbDir: *kbDir})
	if err != nil {
		return err
	}
	if id := strings.TrimSpace(*worker); id != "" {
		campaigns.WorkerID = id
	}
	roots = append(roots, campaigns.Root)
	campaigns.LauncherFinishes = *noFinish
	var scope tools.CampaignScope
	if campaigns.Campaign = fs.Arg(0); campaigns.Campaign != "" {
		if scope, err = campaigns.ActiveScope(context.Background(), ""); err != nil {
			return fmt.Errorf("mcp in %s: %w", campaigns.Root, err)
		}
	}

	memRoot := *root
	if !flagWasSet(fs, "root") {
		memRoot = store.MemoryDir(campaigns.Root)
		if scope.MemoryRoot != "" {
			memRoot = scope.MemoryRoot
		}
	}

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	var st *memory.Store
	if !store.IsDisabledPath(memRoot) {
		st, err = memory.Open(memRoot, c)
		if err != nil {
			return err
		}
		defer st.Close()
	}
	ar, err := resolveCampaignLockedAdapter(*adapterSpec, *adapterCmdJSON, scope, campaigns.Campaign != "")
	if err != nil {
		return err
	}
	srv := &mcp.Server{Memory: st, Verifier: c, Adapter: ar, KBDir: kb.DiscoverDir(cmp.Or(*kbDir, scope.KBDir)), HardwareDir: memory.DiscoverPublicHardwareDir(cmp.Or(*hwDir, scope.HardwareDir)), Roots: roots,
		Campaigns: campaigns, Focused: *toolSet == "campaign", NoFinish: *noFinish}
	return srv.Serve(os.Stdin, os.Stdout)
}

func writeMCPClientConfig(fs *flag.FlagSet, cfgPath, kbDir, adapterSpec, adapterCmdJSON, toolSet string, noFinish bool, extraRoots []string) error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	cmdPath, err := filepath.Abs(exe)
	if err != nil {
		return err
	}
	if cmdOverride := strings.TrimSpace(os.Getenv("KARSI_MCP_COMMAND")); cmdOverride != "" {
		if cmdPath, err = filepath.Abs(cmdOverride); err != nil {
			return err
		}
	}
	setFlags := map[string]string{}
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = f.Value.String() })

	serverArgs := []string{"mcp"}
	for _, name := range []string{"root", "campaign-root", "kb-dir", "hw-dir"} {
		if v, ok := setFlags[name]; ok && v != "" {
			if store.IsDisabledPath(v) {
				serverArgs = append(serverArgs, "--"+name, strings.TrimSpace(v))
				continue
			}
			abs, aerr := filepath.Abs(v)
			if aerr != nil {
				return aerr
			}
			serverArgs = append(serverArgs, "--"+name, abs)
		}
	}
	if adapterSpec != "" {
		absSpec, aerr := filepath.Abs(adapterSpec)
		if aerr != nil {
			return aerr
		}
		if _, serr := os.Stat(absSpec); serr != nil {
			return fmt.Errorf("adapter spec not found: %w", serr)
		}
		serverArgs = append(serverArgs, "--adapter-spec", absSpec)
	}
	if adapterCmdJSON != "" {
		serverArgs = append(serverArgs, "--adapter-cmd", adapterCmdJSON)
	}
	if _, ok := setFlags["tools"]; ok {
		serverArgs = append(serverArgs, "--tools", toolSet)
	}
	if noFinish {
		serverArgs = append(serverArgs, "--no-finish")
	}
	for _, r := range extraRoots {
		absRoot, aerr := filepath.Abs(r)
		if aerr != nil {
			return aerr
		}
		serverArgs = append(serverArgs, "--allow-root", absRoot)
	}
	serverArgs = append(serverArgs, fs.Args()...)

	envMap := map[string]string{}
	if home := strings.TrimSpace(os.Getenv("KARSI_HOME")); home != "" {
		if store.IsDisabledPath(home) {
			envMap["KARSI_HOME"] = home
		} else if abs, aerr := filepath.Abs(home); aerr == nil {
			envMap["KARSI_HOME"] = abs
		}
	}
	if resolvedKB := kb.DiscoverDir(kbDir); resolvedKB != "" {
		if abs, aerr := filepath.Abs(resolvedKB); aerr == nil {
			if info, serr := os.Stat(abs); serr == nil && info.IsDir() {
				envMap["KARSI_KB_DIR"] = abs
			}
		}
	}
	if pubHW := memory.DiscoverPublicHardwareDir(""); pubHW != "" {
		if abs, aerr := filepath.Abs(pubHW); aerr == nil {
			if info, serr := os.Stat(abs); serr == nil && info.IsDir() {
				envMap["KARSI_HARDWARE_DIR"] = abs
			}
		}
	}
	if vbin, verr := verify.DiscoverBinary(""); verr == nil && vbin != "" {
		if abs, aerr := filepath.Abs(vbin); aerr == nil {
			envMap["KARSI_VERIFY_BIN"] = abs
		}
	}

	entry := map[string]any{"command": cmdPath, "args": serverArgs}
	if len(envMap) > 0 {
		entry["env"] = envMap
	}
	absCfg, err := upsertMCPServersJSON(cfgPath, session.MCPServerName, entry)
	if err != nil {
		return err
	}
	return printJSON(map[string]any{"ok": true, "config": absCfg, "server": session.MCPServerName, "command": cmdPath, "args": serverArgs})
}

func upsertMCPServersJSON(cfgPath, serverName string, entry map[string]any) (string, error) {
	absCfg, err := filepath.Abs(cfgPath)
	if err != nil {
		return "", err
	}
	// The file belongs to the user. Follow a link to it, and keep its mode: it can hold keys.
	target, mode := absCfg, os.FileMode(0o644)
	doc := map[string]any{}
	if _, lerr := os.Lstat(absCfg); lerr == nil {
		if target, err = filepath.EvalSymlinks(absCfg); err != nil {
			return "", err
		}
		info, serr := os.Stat(target)
		if serr != nil {
			return "", serr
		}
		mode = info.Mode().Perm()
		raw, rerr := os.ReadFile(absCfg)
		if rerr != nil && !errors.Is(rerr, os.ErrNotExist) {
			return "", rerr
		}
		if len(bytes.TrimSpace(raw)) > 0 {
			if err := json.Unmarshal(raw, &doc); err != nil {
				return "", fmt.Errorf("invalid JSON in %s: %w", absCfg, err)
			}
			if doc == nil {
				return "", fmt.Errorf("invalid JSON in %s: top-level JSON value must be an object", absCfg)
			}
			if berr := os.WriteFile(absCfg+".bak.karsi", raw, 0o600); berr != nil {
				return "", berr
			}
		}
	}
	var servers map[string]any
	if existing, ok := doc["mcpServers"]; ok && existing != nil {
		servers, ok = existing.(map[string]any)
		if !ok {
			return "", fmt.Errorf("%s: mcpServers must be a JSON object", absCfg)
		}
	} else {
		servers = map[string]any{}
	}
	servers[serverName] = entry
	doc["mcpServers"] = servers
	if err := proc.WriteJSON(target, doc, mode); err != nil {
		return "", err
	}
	return absCfg, nil
}
