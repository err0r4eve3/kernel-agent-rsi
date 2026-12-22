package patch

import (
	"testing"
)

func TestValidateLockedRegionsEvolveBlock(t *testing.T) {
	parent := `// header locked
__global__ void k(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // KARSI-EVOLVE-BEGIN
  if (i < n) b[i] = a[i];
  // KARSI-EVOLVE-END
}
// footer locked`

	if !HasLockMarkers(parent) {
		t.Fatalf("expected HasLockMarkers=true")
	}

	// Valid edit strictly inside evolve block.
	good := `// header locked
__global__ void k(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // KARSI-EVOLVE-BEGIN
  if (i < n) {
    float v = a[i];
    b[i] = v * 1.0f;
  }
  // KARSI-EVOLVE-END
}
// footer locked`
	if vs := ValidateLockedRegions(parent, good, LockPolicy{LockSignatures: true}); len(vs) != 0 {
		t.Fatalf("expected no violations for valid inside edit, got %+v", vs)
	}

	// Outside modification must be rejected.
	outsideEdit := `// header modified
__global__ void k(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // KARSI-EVOLVE-BEGIN
  if (i < n) b[i] = a[i];
  // KARSI-EVOLVE-END
}
// footer locked`
	vs := ValidateLockedRegions(parent, outsideEdit, LockPolicy{})
	if len(vs) == 0 || vs[0].Rule != "EVOLVE_BLOCK_BREACH" {
		t.Fatalf("expected EVOLVE_BLOCK_BREACH, got %+v", vs)
	}

	// Deleting markers must be rejected.
	noMarker := `// header locked
__global__ void k(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = a[i];
}
// footer locked`
	vs = ValidateLockedRegions(parent, noMarker, LockPolicy{})
	if len(vs) == 0 || vs[0].Rule != "MARKER_TAMPERED" {
		t.Fatalf("expected MARKER_TAMPERED, got %+v", vs)
	}
}

func TestValidateLockedRegionsExplicitLocked(t *testing.T) {
	parent := `def wrapper():
    # KARSI-LOCKED-BEGIN
    assert x.is_contiguous()
    # KARSI-LOCKED-END
    return 1`

	bad := `def wrapper():
    # KARSI-LOCKED-BEGIN
    pass
    # KARSI-LOCKED-END
    return 2`

	vs := ValidateLockedRegions(parent, bad, LockPolicy{})
	if len(vs) == 0 || vs[0].Rule != "LOCKED_REGION_BREACH" {
		t.Fatalf("expected LOCKED_REGION_BREACH, got %+v", vs)
	}
}

func TestValidateLockedRegionsSignaturesAndNoMarkers(t *testing.T) {
	// No lock markers and signature lock off -> pass.
	if vs := ValidateLockedRegions("int a = 1;", "int a = 2;", LockPolicy{}); len(vs) != 0 {
		t.Fatalf("expected pass without markers, got %+v", vs)
	}

	// CUDA/MACA __global__ signature mutation caught.
	pCUDA := `extern "C" __global__ void mla_decode(const float* q, float* o, int n) {
  if (threadIdx.x < n) o[0] = q[0];
}`
	cCUDAOk := `__device__ float helper(float x) { return x; }
extern "C" __global__ void mla_decode(const float* q, float* o, int n) {
  if (threadIdx.x < n) o[0] = helper(q[0]);
}`
	cCUDABad := `extern "C" __global__ void mla_decode(const float* q, float* o) {
  o[0] = q[0];
}`
	if vs := ValidateLockedRegions(pCUDA, cCUDAOk, LockPolicy{LockSignatures: true}); len(vs) != 0 {
		t.Fatalf("expected helper addition to pass signature check, got %+v", vs)
	}
	vs := ValidateLockedRegions(pCUDA, cCUDABad, LockPolicy{LockSignatures: true})
	if len(vs) == 0 || vs[0].Rule != "SIGNATURE_MUTATED" {
		t.Fatalf("expected SIGNATURE_MUTATED for __global__, got %+v", vs)
	}

	// Triton @triton.jit signature mutation caught.
	pTri := `@triton.jit
def fused_kernel(
    q_ptr,
    k_ptr,
    BLOCK_M: tl.constexpr,
):
    pass`
	cTriBad := `@triton.jit
def fused_kernel(
    q_ptr,
    BLOCK_M: tl.constexpr,
):
    pass`
	vs = ValidateLockedRegions(pTri, cTriBad, LockPolicy{LockSignatures: true})
	if len(vs) == 0 || vs[0].Rule != "SIGNATURE_MUTATED" {
		t.Fatalf("expected SIGNATURE_MUTATED for @triton.jit, got %+v", vs)
	}
}

func TestValidateLockedRegionsBlockCommentAndPythonHash(t *testing.T) {
	pCU := "// header\n// KARSI-EVOLVE-BEGIN\nint x = 1;\n// KARSI-EVOLVE-END\n// locked\n"
	cCU := "// header\n// KARSI-EVOLVE-BEGIN\n/* swallow locked\n// KARSI-EVOLVE-END\n// locked\n"
	if vs := ValidateLockedRegions(pCU, cCU, LockPolicy{}); len(vs) == 0 {
		t.Fatalf("expected unclosed /* inside evolve block rejected")
	}

	pPy := "# header\n# KARSI-EVOLVE-BEGIN\nx = 1\n# KARSI-EVOLVE-END\n# locked\n"
	cPy := "# header\n# KARSI-EVOLVE-BEGIN\n# /* comment in python is safe\nx = 2\n# KARSI-EVOLVE-END\n# locked\n"
	if vs := ValidateLockedRegions(pPy, cPy, LockPolicy{}); len(vs) != 0 {
		t.Fatalf("expected Python comment containing /* allowed, got %+v", vs)
	}

	cPyTQ := "# header\n# KARSI-EVOLVE-BEGIN\n\"\"\"unclosed\n# KARSI-EVOLVE-END\n# locked\n"
	if vs := ValidateLockedRegions(pPy, cPyTQ, LockPolicy{}); len(vs) == 0 {
		t.Fatalf("expected unclosed triple-quoted string inside evolve block rejected")
	}
}
