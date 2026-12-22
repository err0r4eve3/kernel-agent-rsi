package search

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

var firstIntRe = regexp.MustCompile(`\d+`)

// decodeLLMJSON unmarshals a model reply and accepts equivalent spellings of the loosely typed
// fields: {"num_warps":[4,8]} for ["4","8"], and target_cases ["6"] or "case 6" for [6].
// Models switch between these forms freely, and rejecting one wastes the whole turn.
func decodeLLMJSON(text string, out any) error {
	text = patch.AutoRepairJSONText(text)
	dec := json.NewDecoder(strings.NewReader(text))
	dec.UseNumber()
	var tree any
	if err := dec.Decode(&tree); err != nil {
		return err
	}
	normalizeLLMFields(tree)
	b, err := json.Marshal(tree)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, out)
}

func normalizeLLMFields(node any) {
	switch n := node.(type) {
	case []any:
		for _, v := range n {
			normalizeLLMFields(v)
		}
	case map[string]any:
		for key, v := range n {
			switch key {
			case "target_cases":
				n[key] = toCaseList(v)
			case "param_overrides":
				if m, ok := v.(map[string]any); ok {
					for k, x := range m {
						m[k] = scalarText(x)
					}
				}
			case "params":
				if m, ok := v.(map[string]any); ok {
					for k, x := range m {
						list, isList := x.([]any)
						if !isList {
							list = []any{x}
						}
						for i := range list {
							list[i] = scalarText(list[i])
						}
						m[k] = list
					}
				}
			default:
				normalizeLLMFields(v)
			}
		}
	}
}

// scalarText leaves nested values alone, so a structurally wrong reply still fails to decode.
func scalarText(v any) any {
	switch x := v.(type) {
	case json.Number, bool:
		return fmt.Sprint(x)
	}
	return v
}

// toCaseList keeps only entries that name a case number; none means "no specific target".
func toCaseList(v any) []int {
	list, ok := v.([]any)
	if !ok {
		list = []any{v}
	}
	var out []int
	for _, x := range list {
		if m := firstIntRe.FindString(fmt.Sprint(x)); m != "" {
			if id, err := strconv.Atoi(m); err == nil {
				out = append(out, id)
			}
		}
	}
	return out
}
