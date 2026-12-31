package memory

import (
	"path/filepath"
	"testing"
)

// An agent that adds one entry to the profile of its chip must not hide what the public profile measured.
func TestLocalHardwareEntryKeepsPublicLimits(t *testing.T) {
	t.Parallel()
	pub := filepath.Join("..", "..", "hardware", "profiles")
	fp := EnvFingerprint{Hardware: HardwareFingerprint{Arch: "xcore1020"}}
	const limit = "ceiling.pure_read_bandwidth_gbps"
	public, ok, err := openTestMemoryStore(t).MatchHardwareProfile(fp, pub)
	if err != nil || !ok {
		t.Fatalf("public profile: ok=%v err=%v", ok, err)
	}
	want := public.Metrics[limit]
	finding := HardwareFinding{Category: "cliff", Summary: "LDS above 40 KB halves the occupancy"}

	for name, record := range map[string]func(*Store) error{
		"entry in the public ID": func(st *Store) error {
			_, err := st.RecordHardwareFinding(public.ID, nil, finding, pub)
			return err
		},
		"profile of this machine": func(st *Store) error {
			own := EnvFingerprint{Hardware: HardwareFingerprint{Arch: "xcore1020", DeviceName: public.Fingerprint.Hardware.DeviceName, DeviceCount: 2}}
			_, err := st.RecordHardwareFinding("", &own, finding, pub)
			return err
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			st := openTestMemoryStore(t)
			if err := record(st); err != nil {
				t.Fatal(err)
			}
			got, ok, err := st.MatchHardwareProfile(fp, pub)
			if err != nil || !ok {
				t.Fatalf("ok=%v err=%v", ok, err)
			}
			if got.Metrics[limit].Value != want.Value || want.Value == 0 {
				t.Errorf("%s = %v, want %v", limit, got.Metrics[limit].Value, want.Value)
			}
			if len(got.Findings) != len(public.Findings)+1 {
				t.Errorf("got %d findings, want the %d public ones and the new one", len(got.Findings), len(public.Findings))
			}
			if got.ArchSpec == nil || got.ArchSpec.L2CacheBytes == nil {
				t.Errorf("the arch spec lost its limits: %+v", got.ArchSpec)
			}
		})
	}

	st := openTestMemoryStore(t)
	if _, err := st.RecordHardwareMetric(public.ID, nil, HardwareMetric{Key: limit, Value: 1}, pub); err == nil {
		t.Error("a tentative value replaced a verified public one")
	}
	if _, err := st.RecordHardwareFinding("no-chip", nil, finding); err != nil {
		t.Fatal(err)
	}
	if got, ok, err := st.MatchHardwareProfile(EnvFingerprint{}, pub); err != nil || ok {
		t.Errorf("a profile that names no chip matched an unknown chip: %q ok=%v err=%v", got.ID, ok, err)
	}
}

// A verified entry of this machine that counts for one toolchain gives way to the public hardware fact when the
// device runs another toolchain. Otherwise one record takes a limit away from the judge.
func TestStaleLocalEntryGivesWayToThePublicFact(t *testing.T) {
	t.Parallel()
	const key = "ceiling.copy_bandwidth_gbps"
	fp := EnvFingerprint{Hardware: HardwareFingerprint{Arch: "xcore1020", DeviceName: "N260"}}
	base := HardwareProfile{ID: "pub", Public: true, Fingerprint: fp, Metrics: map[string]HardwareMetric{
		key: {Key: key, Value: 1354, Scope: HardwareScopeHardware, Status: HardwareStatusVerified}},
		Findings: []HardwareFinding{{Summary: "first", Status: HardwareStatusVerified}, {Summary: "second", Status: HardwareStatusVerified}}}
	local := HardwareProfile{ID: "pub", Fingerprint: fp, Metrics: map[string]HardwareMetric{
		key: {Key: key, Value: 1300, Scope: HardwareScopeToolchain, Status: HardwareStatusVerified, local: true}},
		Findings: []HardwareFinding{{Summary: "second", Status: HardwareStatusVerified}}}
	p := overlayHardwareProfile(base, local)
	if got := p.Metrics[key].Value; got != 1300 {
		t.Errorf("on this toolchain the local value counts, got %v", got)
	}
	drifted := markToolchainStale(p, false)
	if m := drifted.Metrics[key]; m.Value != 1354 || m.Status != HardwareStatusVerified {
		t.Errorf("on another toolchain got %+v, want the public value", m)
	}
	if spec := drifted.MergeArchSpec(nil); spec.CopyBandwidthGBPS == nil || *spec.CopyBandwidthGBPS != 1354 {
		t.Errorf("the arch spec lost the bandwidth: %+v", spec)
	}
	if len(p.Findings) != 2 || p.Findings[0].Summary == p.Findings[1].Summary {
		t.Errorf("findings without an ID replaced each other: %+v", p.Findings)
	}
}
