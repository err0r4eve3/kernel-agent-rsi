package tools

import "testing"

func TestCheckProtectedDiffAllowsOperatorEpsKeepsTolerancesProtected(t *testing.T) {
	before := `
class Model(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
    def forward(self, x, residual, weight):
        variance = residual.square().mean(dim=-1, keepdim=True)
        normed = residual * torch.rsqrt(variance + self.eps) * weight
        return normed
`
	afterOK := `
@triton.jit
def _norm_k(x_ptr, r_ptr, w_ptr, y_ptr, eps, N: tl.constexpr):
    var = tl.sum(x_ptr) / N
    y = tl.rsqrt(var + eps)
    tl.store(y_ptr, y)

class Model(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
    def forward(self, x, residual, weight):
        y = torch.empty_like(x)
        _norm_k[(1,)](x, residual, weight, y, self.eps, N=64)
        return y
`
	if got := CheckProtectedDiff(before, afterOK, nil); got != "" {
		t.Fatalf("expected operator self.eps / eps in Triton kernel to pass, got %q", got)
	}

	// Real test tolerances must still be protected.
	for _, tc := range []struct {
		name   string
		before string
		after  string
	}{
		{"atol", "assert torch.allclose(a, b, atol=1e-3)", "assert torch.allclose(a, b, atol=1e-1)"},
		{"rtol", "check(a, b, rtol=1e-3)", "check(a, b, rtol=1e-1)"},
		{"tolerance", "tolerance = 1e-4", "tolerance = 1e-1"},
		{"allclose", "ok = torch.allclose(a, b)", "ok = True"},
	} {
		if got := CheckProtectedDiff(tc.before, tc.after, nil); got == "" {
			t.Fatalf("expected %s modification to be rejected by CheckProtectedDiff", tc.name)
		}
	}
}
