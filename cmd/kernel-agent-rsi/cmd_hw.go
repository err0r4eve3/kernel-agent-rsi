package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func envFingerprintFromSnapshot(s probe.EnvSnapshot) memory.EnvFingerprint {
	return memory.EnvFingerprint{
		Hardware: memory.HardwareFingerprint{
			Backend:     s.Backend,
			Vendor:      s.Vendor,
			DeviceName:  s.DeviceName,
			Arch:        s.Arch,
			DeviceCount: s.DeviceCount,
			VRAMBytes:   s.VRAMBytes,
			HostOS:      s.HostOS,
			IsWSL:       s.IsWSL,
		},
		Toolchain: memory.ToolchainFingerprint{
			DriverVersion:   s.DriverVersion,
			RuntimeVersion:  s.RuntimeVersion,
			Compiler:        s.Compiler,
			CompilerVersion: s.CompilerVersion,
			OffloadArch:     s.OffloadArch,
			KeyEnv:          s.KeyEnv,
		},
	}
}

func cmdHW(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: hw <probe|list|show|record|import|export> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("hw "+sub, flag.ContinueOnError)
	memRoot := fs.String("memory-root", store.MemoryDir(""), "memory store root")
	publicDir := fs.String("public-dir", "", "public hardware/profiles directory (auto-discovers KARSI_HARDWARE_DIR or ./hardware/profiles)")
	profileID := fs.String("id", "", "hardware profile ID")
	gpuBackend := fs.String("gpu", "auto", "GPU probe backend: auto|noop|mock|nvidia-smi|rocm-smi|mx-smi")
	device := fs.Int("device", 0, "GPU device index")
	format := fs.String("format", "json", "output format for show: json|summary|arch-spec")
	key := fs.String("key", "", "metric key (e.g. ceiling.copy_bandwidth_gbps)")
	value := fs.Float64("value", 0, "metric numeric value")
	unit := fs.String("unit", "", "metric unit")
	scope := fs.String("scope", "", "hardware|toolchain")
	method := fs.String("method", "", "datasheet|microbench|profiler|ab_eval|probe")
	status := fs.String("status", "", "verified|tentative|stale|refuted")
	category := fs.String("category", "quirk", "finding category")
	finding := fs.String("finding", "", "qualitative finding summary")
	notes := fs.String("notes", "", "optional metric notes")
	episodeID := fs.String("episode-id", "", "L2 episode ID for verified provenance")
	evidenceFile := fs.String("evidence-file", "", "optional file archived as an L2 benchmark episode")
	file := fs.String("file", "", "probe output file to import")
	outPath := fs.String("out", "", "export destination JSON path")
	maxBytes := fs.Int("max-bytes", 1200, "max summary bytes for show --format summary")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}

	cctx, hasCamp, err := resolveCLIActiveCampaign()
	if err != nil {
		return err
	}
	resolvedMem := *memRoot
	if !flagWasSet(fs, "memory-root") && hasCamp && cctx.scope.MemoryRoot != "" {
		resolvedMem = cctx.scope.MemoryRoot
	}
	resolvedPub := *publicDir
	if !flagWasSet(fs, "public-dir") && hasCamp && cctx.scope.HardwareDir != "" {
		resolvedPub = cctx.scope.HardwareDir
	}

	vc, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer vc.Close()
	var st *memory.Store
	if store.IsDisabledPath(resolvedMem) {
		if sub != "list" && sub != "show" {
			return fmt.Errorf("memory store is disabled (%q)", resolvedMem)
		}
	} else {
		st, err = memory.Open(resolvedMem, vc)
		if err != nil {
			return err
		}
		defer st.Close()
	}
	pubDir := memory.DiscoverPublicHardwareDir(resolvedPub)

	switch sub {
	case "probe":
		snap, err := probe.CollectEnvSnapshot(context.Background(), probe.EnvProbeConfig{
			Backend:     *gpuBackend,
			DeviceIndex: *device,
		})
		if err != nil {
			return err
		}
		fp := envFingerprintFromSnapshot(snap)
		id := strings.TrimSpace(*profileID)
		if id == "" {
			id = memory.CanonicalProfileID(fp)
		}
		existing, ok, err := st.GetHardwareProfile(id, pubDir)
		if err != nil {
			return err // saving now would replace the metrics of a profile that is there but cannot be read
		}
		if !ok {
			existing = memory.HardwareProfile{
				Schema:      memory.HardwareProfileSchema,
				ID:          id,
				Fingerprint: fp,
				Metrics:     make(map[string]memory.HardwareMetric),
			}
		} else {
			existing.ID = id
			existing.Public = false
			existing.Fingerprint = fp
		}
		saved, err := st.SaveHardwareProfile(existing)
		if err != nil {
			return err
		}
		return printJSON(saved)

	case "list":
		return dispatchCLITool(context.Background(), cctx, hasCamp, cliToolOptions{
			verifier:    vc,
			memory:      st,
			publicHWDir: pubDir,
		}, "hw_get", map[string]any{"arch": "all"})

	case "show":
		targs := map[string]any{"max_bytes": *maxBytes}
		if !strings.EqualFold(strings.TrimSpace(*format), "summary") {
			targs["max_bytes"] = 1 << 30 // these formats print the whole profile
		}
		if strings.TrimSpace(*profileID) != "" {
			targs["profile_id"] = strings.TrimSpace(*profileID)
		} else {
			snap, serr := probe.CollectEnvSnapshot(context.Background(), probe.EnvProbeConfig{
				Backend:     *gpuBackend,
				DeviceIndex: *device,
			})
			if serr != nil {
				return serr
			}
			targs["arch"] = snap.Arch
			targs["device_name"] = snap.DeviceName
		}
		tr, derr := runCLITool(context.Background(), cctx, hasCamp, cliToolOptions{
			verifier:    vc,
			memory:      st,
			publicHWDir: pubDir,
		}, "hw_get", targs)
		if derr != nil {
			return derr
		}
		m, _ := tr.Data.(map[string]any)
		if found, _ := m["found"].(bool); !found {
			err := fmt.Errorf("no matching hardware profile found (id=%q, public_dir=%q)", *profileID, pubDir)
			observeCLIError(cctx, hasCamp, "hw_get", err)
			return err
		}
		switch strings.ToLower(strings.TrimSpace(*format)) {
		case "summary":
			sum, _ := m["summary"].(string)
			fmt.Println(sum)
			return nil
		case "arch-spec":
			prof, _ := m["profile"].(memory.HardwareProfile)
			return printJSON(prof.MergeArchSpec(nil))
		default:
			return printJSON(json.RawMessage(tr.RawJSON))
		}

	case "record":
		if strings.TrimSpace(*profileID) == "" {
			return fmt.Errorf("--id is required for hw record")
		}
		if strings.TrimSpace(*finding) == "" && strings.TrimSpace(*key) == "" {
			return fmt.Errorf("--key or --finding is required for hw record")
		}
		var rawEvidence string
		if *evidenceFile != "" {
			b, rerr := os.ReadFile(*evidenceFile)
			if rerr != nil {
				return rerr
			}
			rawEvidence = string(b)
		}
		targs := map[string]any{
			"profile_id":   strings.TrimSpace(*profileID),
			"scope":        *scope,
			"status":       *status,
			"episode_id":   strings.TrimSpace(*episodeID),
			"raw_evidence": rawEvidence,
		}
		if strings.TrimSpace(*finding) != "" {
			targs["kind"] = "finding"
			targs["category"] = *category
			targs["summary"] = strings.TrimSpace(*finding)
		} else {
			targs["kind"] = "metric"
			targs["key"] = strings.TrimSpace(*key)
			targs["value"] = *value
			targs["unit"] = *unit
			targs["method"] = *method
			targs["notes"] = *notes
		}
		return dispatchCLITool(context.Background(), cctx, hasCamp, cliToolOptions{
			verifier:    vc,
			memory:      st,
			publicHWDir: pubDir,
		}, "hw_record", targs)

	case "import":
		if strings.TrimSpace(*profileID) == "" || strings.TrimSpace(*file) == "" {
			return fmt.Errorf("--id and --file are required for hw import")
		}
		raw, err := os.ReadFile(*file)
		if err != nil {
			return err
		}
		metrics, findings := memory.ParseProbeOutput(string(raw))
		if len(metrics) == 0 && len(findings) == 0 {
			return fmt.Errorf("no hardware metrics or findings parsed from %q", *file)
		}
		epID := strings.TrimSpace(*episodeID)
		if epID == "" {
			autoID := fmt.Sprintf("hw-import-%d", time.Now().UTC().UnixNano())
			ep, aerr := st.AppendEpisode(memory.EpisodeInput{
				ID:      autoID,
				Kind:    "benchmark",
				Summary: fmt.Sprintf("Imported probe output from %s (%d metrics, %d findings)", filepath.Base(*file), len(metrics), len(findings)),
				Content: string(raw),
			})
			if aerr != nil {
				return aerr
			}
			epID = ep.ID
		}
		var saved memory.HardwareProfile
		for _, m := range metrics {
			m.EpisodeID = epID
			m.Status = memory.HardwareStatusVerified
			if m.Method == "" {
				m.Method = "microbench"
			}
			saved, err = st.RecordHardwareMetric(*profileID, nil, m)
			if err != nil {
				return err
			}
		}
		for _, f := range findings {
			f.EpisodeID = epID
			f.Status = memory.HardwareStatusVerified
			f.Evidence = string(raw)
			saved, err = st.RecordHardwareFinding(*profileID, nil, f)
			if err != nil {
				return err
			}
		}
		return printJSON(map[string]any{
			"profile_id":        saved.ID,
			"episode_id":        epID,
			"metrics_imported":  len(metrics),
			"findings_imported": len(findings),
			"profile":           saved,
		})

	case "export":
		if strings.TrimSpace(*profileID) == "" {
			return fmt.Errorf("--id is required for hw export")
		}
		dest := strings.TrimSpace(*outPath)
		if dest == "" {
			dest = filepath.Join(pubDir, memory.SafeID(*profileID)+".json")
		}
		if err := st.ExportHardwareProfile(*profileID, dest, pubDir); err != nil {
			return err
		}
		return printJSON(map[string]any{"exported": true, "id": *profileID, "out": dest})

	default:
		return fmt.Errorf("unknown hw subcommand %q (expected probe|list|show|record|import|export)", sub)
	}
}
