package harness

import (
	"bytes"
	"cmp"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const maxOperatorContractBytes = 512 * 1024

// dataDependentShapeRe matches torch calls whose result has a size that depends on input values.
var dataDependentShapeRe = regexp.MustCompile(`(?m)^[^#\n]*\.(?:nonzero|argwhere|masked_select|unique|unique_consecutive)\s*\(`)

// PolicyWithControlContext enriches pol with what the control kernel and the files of its judge tell about the
// operator: its schema for zero-GPU shape checks, and whether output sizes depend on input values.
//
// The schema is a FlashInfer definition or an Atrex reference model. judgeFiles can name it, it can lie beside the
// control, and the control itself can be such a model.
func PolicyWithControlContext(pol *verify.PreflightPolicy, controlPath string, controlBytes []byte, judgeFiles ...string) *verify.PreflightPolicy {
	pol = policyWithOperatorSchema(pol, controlPath, controlBytes, judgeFiles)
	if (pol != nil && pol.DataDependentShapes) || !dataDependentShapeRe.Match(controlBytes) {
		return pol
	}
	var cp verify.PreflightPolicy
	if pol != nil {
		cp = *pol
	}
	cp.DataDependentShapes = true
	return &cp
}

func policyWithOperatorSchema(pol *verify.PreflightPolicy, controlPath string, controlBytes []byte, judgeFiles []string) *verify.PreflightPolicy {
	if pol != nil && (strings.TrimSpace(pol.OperatorDefinitionJSON) != "" || strings.TrimSpace(pol.OperatorReferencePy) != "") {
		return pol
	}
	var cp verify.PreflightPolicy
	if pol != nil {
		cp = *pol
	}
	beside := operatorDirs(controlPath)
	if def := cmp.Or(onlyDefinition(judgeFiles), firstDefinition(beside)); def != nil {
		cp.OperatorDefinitionJSON = def.raw
		cp.DestinationPassingStyle = inferControlDPS(string(controlBytes), def.inputs, def.outputs)
		return &cp
	}
	if ref := atrexReference(judgeFiles, beside, controlBytes); ref != "" {
		cp.OperatorReferencePy = ref
		return &cp
	}
	return pol
}

// operatorDirs lists the folders that can hold the files of the operator whose control kernel is at controlPath.
func operatorDirs(controlPath string) []string {
	if strings.TrimSpace(controlPath) == "" {
		return nil
	}
	dir := filepath.Dir(strings.TrimSpace(controlPath))
	if abs, err := filepath.Abs(dir); err == nil {
		dir = abs
	}
	switch strings.ToLower(filepath.Base(dir)) {
	case "solutions", "kernels", "candidates", "src":
		return []string{dir, filepath.Dir(dir)}
	}
	return []string{dir}
}

// readSchemaFile reads a file that may hold the schema of an operator, if it exists and has a plausible size.
func readSchemaFile(path string) []byte {
	info, err := os.Stat(path)
	if err != nil || info.IsDir() || info.Size() > maxOperatorContractBytes {
		return nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	return raw
}

type flashInferDefinition struct {
	raw             string
	inputs, outputs int
}

func readDefinition(path string) *flashInferDefinition {
	raw := readSchemaFile(path)
	var doc struct {
		Inputs  map[string]struct{} `json:"inputs"`
		Outputs map[string]struct{} `json:"outputs"`
	}
	if json.Unmarshal(raw, &doc) != nil || len(doc.Inputs) == 0 || len(doc.Outputs) == 0 {
		return nil
	}
	return &flashInferDefinition{string(raw), len(doc.Inputs), len(doc.Outputs)}
}

func firstDefinition(dirs []string) *flashInferDefinition {
	for _, d := range dirs {
		if def := readDefinition(filepath.Join(d, "definition.json")); def != nil {
			return def
		}
	}
	return nil
}

// onlyDefinition returns the definition among the files of a judge. With two of them nothing tells which one the
// campaign is about.
func onlyDefinition(files []string) *flashInferDefinition {
	var found *flashInferDefinition
	for _, f := range files {
		if !strings.EqualFold(filepath.Ext(f), ".json") {
			continue
		}
		if def := readDefinition(f); def != nil {
			if found != nil && found.raw != def.raw {
				return nil
			}
			found = def
		}
	}
	return found
}

func atrexReference(judgeFiles, dirs []string, controlBytes []byte) string {
	isModel := func(src []byte) bool {
		return bytes.Contains(src, []byte("class Model")) && bytes.Contains(src, []byte("def forward("))
	}
	const name = "reference.py"
	files := slices.DeleteFunc(slices.Clone(judgeFiles), func(f string) bool { return filepath.Base(f) != name })
	for _, d := range dirs {
		files = append(files, filepath.Join(d, name))
	}
	for _, f := range files {
		if raw := readSchemaFile(f); isModel(raw) {
			return string(raw)
		}
	}
	if isModel(controlBytes) {
		return string(controlBytes)
	}
	return ""
}

func inferControlDPS(ctrlSrc string, nIn, nOut int) bool {
	if nOut == 0 || strings.TrimSpace(ctrlSrc) == "" {
		return false
	}
	idx := strings.Index(ctrlSrc, "def run(")
	if idx < 0 {
		return false
	}
	tail := ctrlSrc[idx+len("def run("):]
	depth := 1
	end := -1
	for i := 0; i < len(tail); i++ {
		switch tail[i] {
		case '(', '[', '{':
			depth++
		case ')', ']', '}':
			depth--
			if depth == 0 {
				end = i
			}
		}
		if end >= 0 {
			break
		}
	}
	if end < 0 {
		return false
	}
	paramsRaw := tail[:end]
	count := 0
	pDepth := 0
	cur := strings.Builder{}
	flushParam := func(tok string) {
		t := strings.TrimSpace(tok)
		if t == "" || t == "*" || t == "/" || strings.HasPrefix(t, "*") {
			return
		}
		count++
	}
	for i := 0; i < len(paramsRaw); i++ {
		ch := paramsRaw[i]
		switch ch {
		case '(', '[', '{':
			pDepth++
			cur.WriteByte(ch)
		case ')', ']', '}':
			if pDepth > 0 {
				pDepth--
			}
			cur.WriteByte(ch)
		case ',':
			if pDepth == 0 {
				flushParam(cur.String())
				cur.Reset()
				continue
			}
			cur.WriteByte(ch)
		default:
			cur.WriteByte(ch)
		}
	}
	flushParam(cur.String())
	return count == nIn+nOut
}
