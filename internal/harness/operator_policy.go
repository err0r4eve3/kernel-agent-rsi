package harness

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const maxOperatorContractBytes = 512 * 1024

// PolicyWithControlContext enriches pol with sibling operator schema files (FlashInfer definition.json
// or Atrex reference.py) adjacent to controlPath when unset, turning heuristic T0.5 warnings into
// authoritative zero-GPU schema checks without requiring new CLI flags.
func PolicyWithControlContext(pol *verify.PreflightPolicy, controlPath string, controlBytes []byte) *verify.PreflightPolicy {
	if pol != nil && (strings.TrimSpace(pol.OperatorDefinitionJSON) != "" || strings.TrimSpace(pol.OperatorReferencePy) != "") {
		return pol
	}
	cleanCtrl := strings.TrimSpace(controlPath)
	if cleanCtrl == "" {
		return pol
	}
	absCtrl, err := filepath.Abs(cleanCtrl)
	if err != nil {
		absCtrl = filepath.Clean(cleanCtrl)
	}
	dir := filepath.Dir(absCtrl)
	searchDirs := []string{dir}
	if parent := filepath.Dir(dir); parent != "" && parent != dir {
		base := strings.ToLower(filepath.Base(dir))
		if base == "solutions" || base == "kernels" || base == "candidates" || base == "src" {
			searchDirs = append(searchDirs, parent)
		}
	}

	if defJSON, dps, ok := discoverFlashInferDefinition(searchDirs, controlBytes); ok {
		var cp verify.PreflightPolicy
		if pol != nil {
			cp = *pol
		}
		cp.OperatorDefinitionJSON = defJSON
		cp.DestinationPassingStyle = dps
		return &cp
	}

	if refPy, ok := discoverAtrexReference(searchDirs, absCtrl); ok {
		var cp verify.PreflightPolicy
		if pol != nil {
			cp = *pol
		}
		cp.OperatorReferencePy = refPy
		return &cp
	}

	return pol
}

// readSiblingFile reads a file next to the control kernel, if there is one of a plausible size.
func readSiblingFile(path string) ([]byte, bool) {
	info, err := os.Stat(path)
	if err != nil || info.IsDir() || info.Size() <= 0 || info.Size() > maxOperatorContractBytes {
		return nil, false
	}
	raw, err := os.ReadFile(path)
	return raw, err == nil
}

func discoverFlashInferDefinition(dirs []string, controlBytes []byte) (string, bool, bool) {
	for _, d := range dirs {
		raw, ok := readSiblingFile(filepath.Join(d, "definition.json"))
		if !ok {
			continue
		}
		var doc struct {
			Inputs  map[string]json.RawMessage `json:"inputs"`
			Outputs map[string]json.RawMessage `json:"outputs"`
		}
		if json.Unmarshal(raw, &doc) != nil || len(doc.Inputs) == 0 {
			continue
		}
		dps := inferControlDPS(string(controlBytes), len(doc.Inputs), len(doc.Outputs))
		return string(raw), dps, true
	}
	return "", false, false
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

func discoverAtrexReference(dirs []string, absCtrl string) (string, bool) {
	for _, d := range dirs {
		p := filepath.Join(d, "reference.py")
		if filepath.Clean(p) == filepath.Clean(absCtrl) {
			continue
		}
		raw, ok := readSiblingFile(p)
		if !ok {
			continue
		}
		txt := string(raw)
		if strings.Contains(txt, "class Model") && strings.Contains(txt, "def forward(") {
			return txt, true
		}
	}
	return "", false
}
