package search

import (
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestCheckTrivialDiff(t *testing.T) {
	parent := `__global__ void vec(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = a[i] * 2.0f;
}`

	// Comment & whitespace only.
	commentOnly := `__global__ void vec(const float* a, float* b, int n) {
  // speedup hint
  int i = blockIdx.x * blockDim.x + threadIdx.x; /* noop */
  if (i < n)   b[i] = a[i] * 2.0f;
}`
	res := CheckTrivialDiff(parent, commentOnly)
	if !res.Trivial || res.Reason != "COMMENT_OR_WHITESPACE_ONLY" {
		t.Fatalf("expected COMMENT_OR_WHITESPACE_ONLY, got %+v", res)
	}

	// Pure local variable rename.
	renamed := `__global__ void vec(const float* src, float* dst, int len) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < len) dst[idx] = src[idx] * 2.0f;
}`
	res = CheckTrivialDiff(parent, renamed)
	if !res.Trivial || res.Reason != "NO_SEMANTIC_TOKEN_CHANGE" {
		t.Fatalf("expected NO_SEMANTIC_TOKEN_CHANGE, got %+v", res)
	}

	// Real optimization: #pragma unroll, float4, literal change.
	withUnroll := `__global__ void vec(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  #pragma unroll 4
  if (i < n) b[i] = a[i] * 2.0f;
}`
	if res := CheckTrivialDiff(parent, withUnroll); res.Trivial {
		t.Fatalf("expected #pragma unroll to pass, got %+v", res)
	}
	withVec4 := `__global__ void vec(const float4* a, float4* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = a[i];
}`
	if res := CheckTrivialDiff(parent, withVec4); res.Trivial {
		t.Fatalf("expected float4 to pass, got %+v", res)
	}
}

func TestCheckBottleneckAlignment(t *testing.T) {
	parent := `__global__ void k(float* a, int n) {
  __shared__ float s[256];
  int i = threadIdx.x;
  if (i < n) { s[i] = a[i]; __syncthreads(); a[i] = s[i]; }
}`
	candNoop := `__global__ void k(float* a, int n) {
  __shared__ float buf[256];
  int j = threadIdx.x;
  if (j < n) { buf[j] = a[j]; __syncthreads(); a[j] = buf[j]; }
}`
	zero := int64(0)
	rdZero := &verify.ResourceDiffReport{
		DeltaSmemBytes:  0,
		DeltaSpillBytes: 0,
		DeltaRegs:       &zero,
	}
	res := CheckBottleneckAlignment(parent, candNoop, "shared_mem_lds_bound", rdZero)
	if !res.Trivial || res.Reason != "BOTTLENECK_MISALIGNED_NOOP" {
		t.Fatalf("expected BOTTLENECK_MISALIGNED_NOOP, got %+v", res)
	}

	// LDS reduced -> must pass even if tokens are similar.
	rdBetter := &verify.ResourceDiffReport{
		DeltaSmemBytes:  -32768,
		DeltaSpillBytes: 0,
		DeltaRegs:       &zero,
	}
	if res := CheckBottleneckAlignment(parent, candNoop, "shared_mem_lds_bound", rdBetter); res.Trivial {
		t.Fatalf("expected LDS reduction to pass, got %+v", res)
	}
}
