package gateway

// defaultProposalSchema returns a compact JSON Schema compatible with OpenAI json_schema
// and vLLM/SGLang guided_json for minimal-diff kernel optimization proposals.
func defaultProposalSchema() map[string]any {
	return map[string]any{
		"type":                 "object",
		"additionalProperties": true,
		"properties": map[string]any{
			"hypothesis": map[string]any{"type": "string"},
			"family":     map[string]any{"type": "string"},
			"target_cases": map[string]any{
				"type":  "array",
				"items": map[string]any{"type": "integer"},
			},
			"edits": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type":     "object",
					"required": []string{"search", "replace"},
					"properties": map[string]any{
						"search":  map[string]any{"type": "string"},
						"replace": map[string]any{"type": "string"},
					},
				},
			},
			"hashline_edits": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type":     "object",
					"required": []string{"op", "start_line", "start_hash"},
					"properties": map[string]any{
						"op":         map[string]any{"type": "string", "enum": []string{"swap", "replace", "del", "ins_after", "ins_before"}},
						"start_line": map[string]any{"type": "integer"},
						"start_hash": map[string]any{"type": "string"},
						"end_line":   map[string]any{"type": "integer"},
						"end_hash":   map[string]any{"type": "string"},
						"content":    map[string]any{"type": "string"},
					},
				},
			},
			"param_overrides": map[string]any{
				"type":                 "object",
				"additionalProperties": map[string]any{"type": "string"},
			},
		},
		"required": []string{"hypothesis"},
	}
}

// defaultPlanSchema returns a compact JSON Schema for Plan-Execute ExecutionPlan responses.
func defaultPlanSchema() map[string]any {
	return map[string]any{
		"type":                 "object",
		"additionalProperties": true,
		"properties": map[string]any{
			"goal":       map[string]any{"type": "string"},
			"bottleneck": map[string]any{"type": "string"},
			"steps": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type":     "object",
					"required": []string{"step_id", "hypothesis", "instruction"},
					"properties": map[string]any{
						"step_id":               map[string]any{"type": "string"},
						"hypothesis":            map[string]any{"type": "string"},
						"family":                map[string]any{"type": "string"},
						"instruction":           map[string]any{"type": "string"},
						"zero_llm":              map[string]any{"type": "boolean"},
						"staging_ttl":           map[string]any{"type": "integer"},
						"expect_resource_delta": map[string]any{"type": "string"},
					},
				},
			},
		},
		"required": []string{"goal", "steps"},
	}
}
