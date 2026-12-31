package verify

import "testing"

func TestPlainJSONReplacesOnlyBareNonFiniteNumbers(t *testing.T) {
	t.Parallel()
	for in, want := range map[string]string{
		`{"a": Infinity, "b":-Infinity, "c": [NaN, 1]}`: `{"a": null, "b":null, "c": [null, 1]}`,
		`{"NaN": "x \" Infinity", "b": "\\", "c": NaN}`: `{"NaN": "x \" Infinity", "b": "\\", "c": null}`,
		`{"a": -1}`: `{"a": -1}`,
		`"NaN\`:     `"NaN\`,
	} {
		if got := string(PlainJSON([]byte(in))); got != want {
			t.Errorf("PlainJSON(%s) = %s, want %s", in, got, want)
		}
	}
}
