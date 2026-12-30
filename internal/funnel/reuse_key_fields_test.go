package funnel

import (
	"go/ast"
	"go/parser"
	"go/token"
	"reflect"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

// notInReuseKey lists the ScreenConfig fields that a reused T2 result does not depend on, with the reason.
// A reason starts with "T2 reads it: " when the T2 code uses the field. Every other field must change the key. A new field therefore fails this test until it is in the key or here.
var notInReuseKey = map[string]string{
	// The key holds what the field stands for.
	"ControlPath":    "the key has the SHA-256 of the control",
	"CandidatePath":  "the key has the native signature of the candidate for each case",
	"Adapter":        "T2 reads it: envFP has Adapter.Fingerprint",
	"T1Resident":     "T2 reads it: envFP has the worker command",
	"EnvFingerprint": "it is the start of envFP",
	"Monitor":        "T2 reads it: it is in envFP when EnvFingerprint is empty",
	"DeviceIndex":    "T2 reads it: it is in envFP when EnvFingerprint is empty",

	"ContractProblem": "T1 only copies it into the report",

	// T0 and T1 use the field, and each candidate runs them before the lookup.
	"OracleVersion": "label", "OracleConfig": "T1 checks correctness before the lookup",
	"Policy": "T0 runs before the lookup", "SkipT0": "T0 runs before the lookup", "EvolvedRules": "T0 runs before the lookup",
	"OperatorContract": "T1-micro runs before the lookup",
	"CompileOnly":      "the screen ends before T2", "T1Only": "the screen ends before T2",
	// The T1 gain can change the number of T2 pairs. The reused result had enough pairs for its own verdict.
	"ScreenSamples": "T1 only", "EarlyStopLambda": "T1 only", "EarlyStopKMin": "T1 only", "EarlyStopDelta": "T1 only",
	"AuditAllRejected": "T1 only", "T1PruneMaxRegressionPct": "T1 only", "T1PruneAuditRate": "T1 only",
	"DisableISAGate": "the ISA gate runs before the lookup", "ISAGate": "the ISA gate runs before the lookup",

	// The field says who asked, or where files go.
	"Ctx": "T2 reads it: cancellation", "Verifier": "T2 reads it: client handle", "MemoryStore": "episode output", "EpisodeID": "label",
	"SubmissionID": "label", "CampaignID": "label", "Task": "label", "Hypothesis": "label", "Confirmed": "label",
	"Family": "label", "Parent": "label", "OutputDir": "T2 reads it: output path", "RecordFile": "output path",
	"CacheFile": "T1 baseline cache path", "SharedCacheRoot": "compile cache path", "UQStateFile": "T2 reads it: statistics kept across screens",
	"AuditLosses": "T2 reads it: statistics that are not in the reused result", "DriftAlpha": "T2 reads it: statistics that are not in the reused result",
	"DriftDelta": "T2 reads it: statistics that are not in the reused result",

	// The field decides if there is a lookup.
	"ResultCacheFile": "the cache itself", "DisableIdenticalBinaryShortCircuit": "it turns the cache off",
	"Confirmation": "T2 reads it: a confirmation must be fresh, so it has no ResultCacheFile",
}

func reuseKeyOf(cfg ScreenConfig) string {
	s := &screenRun{cfg: cfg, ctrlSHA: "control", envFP: "env", candSigs: map[int]string{0: "a", 1: "a"}}
	return s.reuseKey()
}

// fillNonZero sets v to a value that differs from the zero value, one element deep for containers.
func fillNonZero(v reflect.Value) bool {
	switch v.Kind() {
	case reflect.Bool:
		v.SetBool(true)
	case reflect.Int, reflect.Int64:
		v.SetInt(v.Int() + 1)
	case reflect.Uint64:
		v.SetUint(v.Uint() + 1)
	case reflect.Float64:
		v.SetFloat(v.Float() + 1.5)
	case reflect.String:
		v.SetString(v.String() + "x")
	case reflect.Pointer:
		v.Set(reflect.New(v.Type().Elem()))
		return fillNonZero(v.Elem())
	case reflect.Slice:
		v.Set(reflect.MakeSlice(v.Type(), 1, 1))
		return fillNonZero(v.Index(0))
	case reflect.Map:
		k, e := reflect.New(v.Type().Key()).Elem(), reflect.New(v.Type().Elem()).Elem()
		if !fillNonZero(k) || !fillNonZero(e) {
			return false
		}
		v.Set(reflect.MakeMap(v.Type()))
		v.SetMapIndex(k, e)
	case reflect.Interface:
		if v.NumMethod() > 0 {
			return false // a handle, such as a context
		}
		v.Set(reflect.ValueOf("x"))
	case reflect.Struct:
		for i := range v.NumField() {
			if v.Field(i).CanSet() && !fillNonZero(v.Field(i)) {
				return false
			}
		}
	default:
		return false
	}
	return true
}

// changingFields walks nested settings, so that each field of VerdictOpts is checked on its own.
func changingFields(t *testing.T, base ScreenConfig, typ reflect.Type, path []int, name string, visit func(name string, changed bool)) {
	t.Helper()
	for i := range typ.NumField() {
		f := typ.Field(i)
		at := append(append([]int{}, path...), i)
		full := name + f.Name
		if _, skip := notInReuseKey[full]; skip {
			continue
		}
		if f.Type.Kind() == reflect.Struct {
			changingFields(t, base, f.Type, at, full+".", visit)
			continue
		}
		cfg := base
		if !fillNonZero(reflect.ValueOf(&cfg).Elem().FieldByIndex(at)) {
			t.Fatalf("%s: the test cannot set a %s; extend fillNonZero", full, f.Type)
		}
		visit(full, reuseKeyOf(cfg) != reuseKeyOf(base))
	}
}

func TestReuseKeyCoversEveryScreenConfigField(t *testing.T) {
	base := ScreenConfig{ResultCacheFile: "cache.json", Cases: []int{0}, T1Resident: &adapter.ResidentWorker{},
		CaseSpecs: map[int]CasePhysicsSpec{0: {Bytes: 1}}}
	if reuseKeyOf(base) == "" {
		t.Fatal("the base config must have a key")
	}
	typ := reflect.TypeFor[ScreenConfig]()
	checked := 0
	changingFields(t, base, typ, nil, "", func(name string, changed bool) {
		checked++
		if !changed {
			t.Errorf("ScreenConfig.%s does not change the reuse key. Put it in screenRun.reuseKey, or in notInReuseKey with the reason that a reused T2 result does not depend on it", name)
		}
	})
	if checked < 15 {
		t.Fatalf("checked only %d fields", checked)
	}
	for name := range notInReuseKey {
		f, ok := typ.FieldByName(name)
		if !ok {
			t.Errorf("notInReuseKey lists %q, which ScreenConfig does not have", name)
			continue
		}
		cfg := base
		if v := reflect.ValueOf(&cfg).Elem().FieldByIndex(f.Index); f.Type.Kind() == reflect.Func || !fillNonZero(v) {
			continue // a handle that JSON cannot hold
		}
		if key := reuseKeyOf(cfg); key != "" && key != reuseKeyOf(base) {
			t.Errorf("ScreenConfig.%s is in the reuse key now; delete it from notInReuseKey", name)
		}
	}
}

// The check must fail when a result depends on a field that is not in the key, as with ArchSpec in December 2026.
func TestReuseKeyCheckFindsAMissingField(t *testing.T) {
	reason := notInReuseKey["OracleConfig"]
	delete(notInReuseKey, "OracleConfig")
	defer func() { notInReuseKey["OracleConfig"] = reason }()
	base := ScreenConfig{ResultCacheFile: "cache.json", Cases: []int{0}}
	missed := map[string]bool{}
	changingFields(t, base, reflect.TypeFor[ScreenConfig](), nil, "", func(name string, changed bool) {
		if !changed {
			missed[name] = true
		}
	})
	if !missed["OracleConfig"] {
		t.Fatalf("a field outside the key went unnoticed: %v", missed)
	}
}

// A reason can become false when T2 starts to read a field, as with ArchSpec in b7fae1c.
func TestReuseKeyReasonsMatchWhatT2Reads(t *testing.T) {
	const admits = "T2 reads it: "
	read := map[string]bool{}
	for _, file := range []string{"stage_t2.go", "stage_report.go"} {
		f, err := parser.ParseFile(token.NewFileSet(), file, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		ast.Inspect(f, func(n ast.Node) bool {
			if sel, ok := n.(*ast.SelectorExpr); ok {
				switch x := sel.X.(type) {
				case *ast.Ident: // cfg.Field
					read[sel.Sel.Name] = read[sel.Sel.Name] || x.Name == "cfg"
				case *ast.SelectorExpr: // s.cfg.Field
					read[sel.Sel.Name] = read[sel.Sel.Name] || x.Sel.Name == "cfg"
				}
			}
			return true
		})
	}
	if !read["Cases"] {
		t.Fatal("found no config reads in the T2 files")
	}
	for name, reason := range notInReuseKey {
		if says := strings.HasPrefix(reason, admits); read[name] && !says {
			t.Errorf("T2 reads ScreenConfig.%s now. Put it in screenRun.reuseKey, or start its reason with %q and say why the result does not depend on it", name, admits)
		} else if says && !read[name] {
			t.Errorf("T2 does not read ScreenConfig.%s; correct its reason", name)
		}
	}
}
