package search

import (
	"reflect"
	"testing"
)

func TestParseLLMProposalAcceptsNumericParamsAndStringCases(t *testing.T) {
	raw := `{"hypothesis":"sweep block","family":"tiling","target_cases":["1","case 5"],"param_overrides":{"BLOCK":256,"UNROLL":true},"tune_space":{"params":{"BLOCK":[128,256,512],"NUM_WARPS":4},"strategy":"grid"}}`
	p, err := ParseLLMProposal(raw)
	if err != nil {
		t.Fatalf("ParseLLMProposal failed: %v", err)
	}
	if !reflect.DeepEqual(p.TargetCases, []int{1, 5}) {
		t.Fatalf("TargetCases=%v, want [1 5]", p.TargetCases)
	}
	if p.ParamOverrides["BLOCK"] != "256" || p.ParamOverrides["UNROLL"] != "true" {
		t.Fatalf("ParamOverrides=%v", p.ParamOverrides)
	}
	if p.TuneSpace == nil || !reflect.DeepEqual(p.TuneSpace.Params["BLOCK"], []string{"128", "256", "512"}) || !reflect.DeepEqual(p.TuneSpace.Params["NUM_WARPS"], []string{"4"}) {
		t.Fatalf("TuneSpace=%+v", p.TuneSpace)
	}
}

func TestParseExecutionPlanAcceptsLooseTargetCasesAndParams(t *testing.T) {
	raw := `{"goal":"fuse","steps":[{"step_id":"s1","instruction":"tune","target_cases":"case 3","param_space":{"params":{"BLOCK":[64,128]}}}]}`
	pl, err := ParseExecutionPlan(raw)
	if err != nil {
		t.Fatalf("ParseExecutionPlan failed: %v", err)
	}
	if len(pl.Steps) != 1 || !reflect.DeepEqual(pl.Steps[0].TargetCases, []int{3}) {
		t.Fatalf("Steps=%+v", pl.Steps)
	}
	if pl.Steps[0].ParamSpace == nil || !reflect.DeepEqual(pl.Steps[0].ParamSpace.Params["BLOCK"], []string{"64", "128"}) {
		t.Fatalf("ParamSpace=%+v", pl.Steps[0].ParamSpace)
	}
}
