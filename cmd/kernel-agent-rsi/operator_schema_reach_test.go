package main

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// The FlashInfer adapter names the operator definition among its files, far from the baseline, and the judge reads a
// sealed copy of the baseline, so none of the static checks saw the definition. Its shapes must reach the quick screen,
// the judge and the lint tool, which then refuse a draft that is wrong on rows with padding before it uses the GPU.
func TestTheDefinitionOfTheAdapterReachesEveryStaticCheck(t *testing.T) {
	t.Parallel()
	kernel := func(latency, rowStride string) string {
		return `import torch
import triton
import triton.language as tl

latency_us = ` + latency + `

@triton.jit
def _double(k_ptr, out_ptr, ks0, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    tl.store(out_ptr + pid * BLOCK_D + offs, 2.0 * tl.load(k_ptr + pid * ` + rowStride + ` + offs))

def run(k):
    m = k.shape[0]
    out = torch.empty((m, 64), device=k.device, dtype=k.dtype)
    _double[(m,)](k, out, k.stride(0), BLOCK_D=64)
    return out
`
	}
	for _, defined := range []bool{true, false} {
		f := newCampaignFixture(t)
		if defined {
			var spec adapter.CmdAdapterSpec
			raw, err := os.ReadFile(f.spec)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(raw, &spec); err != nil {
				t.Fatal(err)
			}
			f.write("row_double.json", `{"name":"row_double","axes":{"M":{"type":"var"},"D":{"type":"const","value":64}},
				"inputs":{"k":{"shape":["M","D"],"dtype":"bfloat16"}},"outputs":{"out":{"shape":["M","D"],"dtype":"bfloat16"}}}`)
			spec.HarnessFiles = append(spec.HarnessFiles, "row_double.json")
			if raw, err = json.Marshal(spec); err != nil {
				t.Fatal(err)
			}
			f.write("spec.json", string(raw))
		}
		f.write("config.json", `{"cases":[1,2],"timing_mode":"warm","paired_procs":3,"paired_samples":2,"flush_bytes":1024,"adaptive_t2":false,"arch_spec":{"name":"gfx1100","warp_size":64}}`)
		f.run(new(search.CampaignNextView), "start", "--campaign", "c1", "--baseline", f.write("root.py", kernel("100", "ks0")), "--adapter-spec", f.spec, "--config", f.cfg)

		// This draft is right only when the rows of k lie next to each other.
		contiguous := kernel("80", "BLOCK_D")
		submit := func(src, purpose string) verify.Outcome {
			var rep search.SubmissionReply
			f.run(&rep, "submit", "--path", f.write("cand.py", src), "--purpose", purpose, "--parent", "root", "--family", "layout", "--hypothesis", "fewer arguments", "--wait")
			var res struct {
				Verdict    string `json:"verdict"`
				ErrorStage string `json:"error_stage"`
			}
			if err := json.Unmarshal(rep.Result, &res); err != nil {
				t.Fatalf("%v: %+v", err, rep)
			}
			return verify.OutcomeOf(res.Verdict, res.ErrorStage)
		}
		var lint verify.LintReport
		if failed := f.serve("--tools", "all", "c1").call("lint", map[string]any{"domain": "kernel", "content": contiguous, "campaign": "c1"}, &lint); failed != "" && !defined {
			t.Fatal(failed)
		}
		want := verify.OutcomeFaster
		if defined {
			want = verify.OutcomeNotBuilt
		}
		if quick, score := submit(contiguous, "quick"), submit(contiguous, "score"); quick != want || score != want || lint.Passed == defined {
			t.Errorf("definition named=%v: outcome of quick %d, of score %d, want %d; lint passed=%v", defined, quick, score, want, lint.Passed)
		}
		if got := submit(kernel("70", "ks0"), "score"); got != verify.OutcomeFaster {
			t.Errorf("definition named=%v: a draft that follows the stride must be judged, outcome %d", defined, got)
		}
	}
}
