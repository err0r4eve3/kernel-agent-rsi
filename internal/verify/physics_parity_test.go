package verify

import (
	"math"
	"math/rand"
	"testing"
)

// TestPhysicsSpecMatchesRustAttentionRoofline checks the Go/Rust formula parity invariant across
// deterministic random and edge-case attention workloads (odd causal seq_kv, FP8 scale bytes,
// sparse_attn top-k, flash_mla, flash_attn). It asserts integer read+write conservation and exact
// agreement with Rust's AttentionRoofline min_hbm_bytes so directional checks never false-fail.
func TestPhysicsSpecMatchesRustAttentionRoofline(t *testing.T) {
	c, err := NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	peak := 100000.0
	bw := 2000.0
	readBW := 2400.0
	writeBW := 800.0
	lf := 2.0
	arch := ArchSpec{
		PeakGFLOPS:             &peak,
		CopyBandwidthGBPS:      &bw,
		PureReadBandwidthGBPS:  &readBW,
		PureWriteBandwidthGBPS: &writeBW,
		LaunchFloorUs:          &lf,
	}

	u64 := func(v uint64) *uint64 { return &v }
	f64 := func(v float64) *float64 { return &v }

	cases := []struct {
		name string
		spec AttentionWorkloadSpec
	}{
		{
			name: "odd_causal_flash_attn",
			spec: AttentionWorkloadSpec{
				OpType: "flash_attn", Batch: 1, NumHeadsQ: 7, NumHeadsKV: 1,
				SeqQ: 3, SeqKV: 1025, HeadDimQK: 65, HeadDimV: 63, DtypeBytes: 2,
				Causal: true, MeasuredUs: 50.0,
			},
		},
		{
			name: "fp8_mla_non_mult_128",
			spec: AttentionWorkloadSpec{
				OpType: "flash_mla", Batch: 3, NumHeadsQ: 8, NumHeadsKV: 1,
				SeqQ: 1, SeqKV: 127, HeadDimQK: 577, HeadDimV: 511, HeadDimRoPE: u64(64),
				DtypeBytes: 2, KVDtypeBytes: u64(1), RoPEDtypeBytes: u64(2),
				NumSplits: u64(3), MeasuredUs: 80.0,
			},
		},
		{
			name: "sparse_attn_topk_gather",
			spec: AttentionWorkloadSpec{
				OpType: "sparse_attn", Batch: 2, NumHeadsQ: 16, NumHeadsKV: 2,
				SeqQ: 5, SeqKV: 4097, HeadDimQK: 128, HeadDimV: 128, DtypeBytes: 2,
				TopK: u64(129), GatherAmplification: f64(1.37), Causal: true, MeasuredUs: 120.0,
			},
		},
		{
			name: "sparse_attn_no_topk_causal",
			spec: AttentionWorkloadSpec{
				OpType: "sparse_attn", Batch: 2, NumHeadsQ: 4, NumHeadsKV: 1,
				SeqQ: 9, SeqKV: 333, HeadDimQK: 96, HeadDimV: 80, DtypeBytes: 2,
				Causal: true, MeasuredUs: 40.0,
			},
		},
	}

	rng := rand.New(rand.NewSource(20261229))
	ops := []string{"flash_mla", "flash_attn", "sparse_attn"}
	for i := range 24 {
		op := ops[i%len(ops)]
		kvDB := uint64(2)
		if rng.Intn(2) == 0 {
			kvDB = 1
		}
		spec := AttentionWorkloadSpec{
			OpType:       op,
			Batch:        uint64(1 + rng.Intn(8)),
			NumHeadsQ:    uint64(1 + rng.Intn(16)),
			NumHeadsKV:   uint64(1 + rng.Intn(4)),
			SeqQ:         uint64(1 + rng.Intn(17)),
			SeqKV:        uint64(1 + rng.Intn(4099)),
			HeadDimQK:    uint64(32 + rng.Intn(545)),
			HeadDimV:     uint64(32 + rng.Intn(512)),
			DtypeBytes:   uint64(1 + rng.Intn(2)*1),
			KVDtypeBytes: u64(kvDB),
			Causal:       rng.Intn(2) == 1,
			MeasuredUs:   100.0,
		}
		if op == "flash_mla" && rng.Intn(2) == 1 {
			rope := uint64(rng.Intn(int(spec.HeadDimQK)))
			spec.HeadDimRoPE = u64(rope)
			spec.RoPEDtypeBytes = u64(uint64(1 + rng.Intn(2)))
		}
		if op == "sparse_attn" && rng.Intn(2) == 1 {
			spec.TopK = u64(uint64(1 + rng.Intn(int(spec.SeqKV)+10)))
			spec.GatherAmplification = f64(1.0 + rng.Float64()*0.8)
		}
		if rng.Intn(2) == 1 {
			spec.NumSplits = u64(uint64(1 + rng.Intn(5)))
		}
		cases = append(cases, struct {
			name string
			spec AttentionWorkloadSpec
		}{name: "rand", spec: spec})
	}

	for idx, tc := range cases {
		ps, ok := PhysicsSpecFromAttentionWorkload(tc.spec)
		if !ok {
			t.Fatalf("case %d (%s): PhysicsSpecFromAttentionWorkload returned !ok", idx, tc.name)
		}
		rep, err := c.AttentionRoofline(tc.spec, arch)
		if err != nil {
			t.Fatalf("case %d (%s): AttentionRoofline error: %v", idx, tc.name, err)
		}
		if ps.Bytes != math.Trunc(ps.Bytes) || ps.ReadBytes != math.Trunc(ps.ReadBytes) || ps.WriteBytes != math.Trunc(ps.WriteBytes) {
			t.Fatalf("case %d (%s): non-integer byte counts: %+v", idx, tc.name, ps)
		}
		sum := uint64(ps.ReadBytes) + uint64(ps.WriteBytes)
		total := uint64(ps.Bytes)
		if sum != total {
			t.Fatalf("case %d (%s): read+write %d != total %d", idx, tc.name, sum, total)
		}
		if total != rep.MinHBMBytes {
			t.Fatalf("case %d (%s): Go total bytes %d != Rust min_hbm_bytes %d (spec=%+v)", idx, tc.name, total, rep.MinHBMBytes, tc.spec)
		}
		if math.Abs(ps.Flops-rep.FLOPs) > 1e-6*math.Max(1.0, rep.FLOPs) {
			t.Fatalf("case %d (%s): Go flops %.6f != Rust flops %.6f (spec=%+v)", idx, tc.name, ps.Flops, rep.FLOPs, tc.spec)
		}
		rb, wb := ps.ReadBytes, ps.WriteBytes
		dir, err := c.RooflineDirectional(tc.spec.MeasuredUs, ps.Flops, ps.Bytes, &rb, &wb, peak, bw, readBW, writeBW, lf)
		if err != nil {
			t.Fatalf("case %d (%s): RooflineDirectional rejected Go physics spec: %v", idx, tc.name, err)
		}
		if math.Abs(dir.MemoryUs-rep.Roofline.MemoryUs) > 1e-6*math.Max(1.0, rep.Roofline.MemoryUs) {
			t.Fatalf("case %d (%s): directional MemoryUs %.6f != AttentionRoofline MemoryUs %.6f (read=%.0f write=%.0f)",
				idx, tc.name, dir.MemoryUs, rep.Roofline.MemoryUs, rb, wb)
		}
		if math.Abs(dir.ComputeUs-rep.Roofline.ComputeUs) > 1e-6*math.Max(1.0, rep.Roofline.ComputeUs) {
			t.Fatalf("case %d (%s): directional ComputeUs %.6f != AttentionRoofline ComputeUs %.6f",
				idx, tc.name, dir.ComputeUs, rep.Roofline.ComputeUs)
		}
	}
}
