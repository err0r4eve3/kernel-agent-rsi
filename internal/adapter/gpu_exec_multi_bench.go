package adapter

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// measure runs the isolated multi-case benchmark (ONE fresh subprocess for all cases in
// this ABBA slot) and emits per-case payloads.
func (r *multiRun) measure() error {
	mon, envProto, err := r.startEnvironmentProtocol()
	if err != nil {
		return err
	}
	bTemplate := r.spec.BenchMultiCmd
	usedGraphReplay := false
	usedGraphReps := 0
	if ShouldUseGraphReplayMulti(r.spec, *r.timingMode, r.cases) {
		usedGraphReplay = true
		usedGraphReps = graphReplayReps(r.spec)
		r.baseVars["graph_reps"] = strconv.Itoa(usedGraphReps)
		bTemplate = r.spec.BenchGraphMultiCmd
	}
	bOut, bErr, err := r.runStep(bTemplate, r.baseVars)
	if err != nil {
		return fmt.Errorf("bench_multi_cmd failed: %w (stderr=%s)", err, boundDiag(bErr))
	}
	RecordEnvironmentTelemetry(envProto, mon, "after")

	var multiParsed struct {
		Cases map[string]benchOutput `json:"cases"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(string(bOut))), &multiParsed); err != nil {
		return fmt.Errorf("parse bench_multi_cmd JSON: %w (raw=%s)", err, boundDiag(bOut))
	}
	results := map[string]MeasureResult{}
	for _, cid := range r.cases {
		key := strconv.Itoa(cid)
		bo, ok := multiParsed.Cases[key]
		if !ok || len(bo.SamplesUs) == 0 {
			return fmt.Errorf("bench_multi_cmd missing samples_us for case %d", cid)
		}
		flushes := 0
		if *r.timingMode == "cold" && bo.PreCallFlushes != nil {
			flushes = *bo.PreCallFlushes
		}
		var coldProto map[string]any
		if *r.timingMode == "cold" {
			coldProto = r.coldProtocol(len(bo.SamplesUs), flushes)
		}
		res := r.result(cid)
		res.SamplesUs = bo.SamplesUs
		res.MedianUs = medianFloat64(bo.SamplesUs)
		res.ColdProtocol = coldProto
		res.EnvironmentProtocol = envProto
		res.GraphReplay = usedGraphReplay
		res.GraphReplayReps = usedGraphReps
		results[key] = res
	}
	return json.NewEncoder(r.stdout).Encode(map[string]any{"results": results})
}
