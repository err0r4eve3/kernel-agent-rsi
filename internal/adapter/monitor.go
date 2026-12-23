package adapter

import (
	"context"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
)

const (
	ColdSchema        = "kernel-agent-rsi-cold/v1"
	EnvironmentSchema = "kernel-agent-rsi-env/v1"
)

// Monitor reads integer GPU utilization percentage (0..100).
type Monitor interface {
	ReadUsage() (int, error)
}

type gpuMonitorAdapter struct {
	p *probe.GPUProbe
}

func (m gpuMonitorAdapter) ReadUsage() (int, error) {
	return m.p.ReadUsage(context.Background())
}

// GetMonitor constructs a GPU utilization monitor backed by the canonical L0 probe.GPUProbe.
func GetMonitor(backend string, deviceIndex int) (Monitor, error) {
	return GetMonitorExcludingPGID(backend, deviceIndex, 0)
}

// GetMonitorExcludingPGID constructs a GPU monitor that excludes processes belonging to excludePGID
// (such as an active ResidentWorker subprocess group) when counting foreign compute processes.
func GetMonitorExcludingPGID(backend string, deviceIndex, excludePGID int) (Monitor, error) {
	gp, err := probe.NewGPUProbe(probe.GPUConfig{
		Backend:     backend,
		DeviceIndex: deviceIndex,
		ExcludePGID: excludePGID,
	})
	if err != nil {
		return nil, err
	}
	return gpuMonitorAdapter{p: gp}, nil
}

// MakeEnvironmentProtocol creates a fresh `kernel-agent-rsi-env/v1` record.
func MakeEnvironmentProtocol(backend string) map[string]any {
	if backend == "" {
		backend = "noop"
	}
	return map[string]any{
		"schema":  EnvironmentSchema,
		"backend": backend,
	}
}

// RecordEnvironmentReading captures one utilization reading into proto[key].
func RecordEnvironmentReading(proto map[string]any, mon Monitor, key string) {
	val, err := mon.ReadUsage()
	if err != nil {
		proto[key] = nil
		proto[key+"_error"] = err.Error()
		return
	}
	proto[key] = val
}

// Telemetry holds optional extended GPU stability signals alongside utilization.
type Telemetry struct {
	UtilPercent     int
	SMClockMHz      *int
	TempC           *int
	ThrottleReasons string
}

// ReadTelemetryBestEffort delegates extended clock/temp/throttle probing to probe.GPUProbe.
func ReadTelemetryBestEffort(mon Monitor) (Telemetry, error) {
	if gm, ok := mon.(gpuMonitorAdapter); ok {
		tel, err := gm.p.ReadTelemetryBestEffort(context.Background())
		return Telemetry{
			UtilPercent:     tel.UtilPercent,
			SMClockMHz:      tel.SMClockMHz,
			TempC:           tel.TempC,
			ThrottleReasons: tel.ThrottleReasons,
		}, err
	}
	u, err := mon.ReadUsage()
	return Telemetry{UtilPercent: u}, err
}

// RecordEnvironmentTelemetry captures the exclusive-use metric plus optional clock/temp/throttle fields.
func RecordEnvironmentTelemetry(proto map[string]any, mon Monitor, phase string) {
	if gm, ok := mon.(gpuMonitorAdapter); ok && gm.p.SupportsForeignProcs() {
		proto["activity_metric"] = "foreign_compute_procs"
		n, err := gm.p.ForeignProcsSettled(context.Background())
		if err != nil {
			proto["foreign_procs_"+phase] = nil
			proto["foreign_procs_"+phase+"_error"] = err.Error()
		} else {
			proto["foreign_procs_"+phase] = n
		}
		if tel, terr := ReadTelemetryBestEffort(mon); terr == nil {
			proto["util_percent_"+phase] = tel.UtilPercent
			recordTelemetryExtras(proto, tel, phase)
		}
		return
	}
	key := phase + "_percent"
	tel, err := ReadTelemetryBestEffort(mon)
	if err != nil {
		proto[key] = nil
		proto[key+"_error"] = err.Error()
		return
	}
	proto[key] = tel.UtilPercent
	recordTelemetryExtras(proto, tel, phase)
}

// BenignThrottleMask covers NVML GpuIdle (0x1) and ApplicationsClocksSetting (0x2).
const BenignThrottleMask uint64 = probe.BenignThrottleMask

// ThrottleActive reports whether an nvidia-smi throttle-reason value indicates real throttling.
func ThrottleActive(reason string) bool {
	return probe.ThrottleActive(reason)
}

func recordTelemetryExtras(proto map[string]any, tel Telemetry, phase string) {
	if tel.SMClockMHz != nil {
		proto["sm_clock_mhz_"+phase] = *tel.SMClockMHz
	}
	if tel.TempC != nil {
		proto["temp_c_"+phase] = *tel.TempC
	}
	if ThrottleActive(tel.ThrottleReasons) {
		proto["throttle_reasons"] = tel.ThrottleReasons
	}
}

// ParseRocmPids delegates to probe.ParseRocmPids.
func ParseRocmPids(stdout, stderr string) (int, error) {
	return probe.ParseRocmPids(stdout, stderr)
}

// CountPIDLines delegates to probe.CountPIDLines.
func CountPIDLines(out string) int {
	return probe.CountPIDLines(out)
}
