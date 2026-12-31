package datarsi

import "testing"

// A run is named after its operator, and after a building block only when no operator is in the path.
func TestOperatorNamePrefersTheWholeOperator(t *testing.T) {
	for path, want := range map[string]string{
		"runs/fused_add_rms_norm/s1": "fused_add_rms_norm",
		"runs/rms_norm/s1":           "rms_norm",
		"runs/mrope-3d/s1":           "mrope",
	} {
		if got := inferOperatorName(path); got != want {
			t.Errorf("%s: operator %q, want %q", path, got, want)
		}
	}
}
