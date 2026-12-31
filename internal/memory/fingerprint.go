package memory

import "github.com/err0r4eve3/kernel-agent-rsi/internal/probe"

// FingerprintOf returns the identity under which hardware profiles are stored and matched.
func FingerprintOf(s probe.EnvSnapshot) EnvFingerprint {
	return EnvFingerprint{
		Hardware: HardwareFingerprint{
			Backend:     s.Backend,
			Vendor:      s.Vendor,
			DeviceName:  s.DeviceName,
			Arch:        s.Arch,
			DeviceCount: s.DeviceCount,
			VRAMBytes:   s.VRAMBytes,
			HostOS:      s.HostOS,
			IsWSL:       s.IsWSL,
		},
		Toolchain: ToolchainFingerprint{
			DriverVersion:   s.DriverVersion,
			RuntimeVersion:  s.RuntimeVersion,
			Compiler:        s.Compiler,
			CompilerVersion: s.CompilerVersion,
			OffloadArch:     s.OffloadArch,
			KeyEnv:          s.KeyEnv,
		},
	}
}
