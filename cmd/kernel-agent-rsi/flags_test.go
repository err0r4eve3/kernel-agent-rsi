package main

import (
	"reflect"
	"testing"
)

func TestExpandProfileCmdVars(t *testing.T) {
	in := []string{"python3", "{spec_dir}/fi_harness.py", "profile", "--cfg", "{config_dir}/cfg.json", "--src", "{source}", "--case", "{case}"}
	got := expandProfileCmdVars(in, "/opt/spec", "/opt/cfg")
	want := []string{"python3", "/opt/spec/fi_harness.py", "profile", "--cfg", "/opt/cfg/cfg.json", "--src", "{source}", "--case", "{case}"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}
