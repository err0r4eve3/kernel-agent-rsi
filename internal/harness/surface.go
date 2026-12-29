package harness

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"path"
	"sort"
	"strings"
)

// Tree maps normalized relative harness paths to file contents.
// The edit contract is omitted-is-inherited (distilled from Harness2 core/tree.py).
type Tree map[string]string

// SurfaceSpec defines the editable surface of the kernel agent harness, distinguishing
// expensive always-on prompt context from cheap on-demand skills/kb/scripts/hooks.
type SurfaceSpec struct {
	Name             string   `json:"name"`
	AlwaysOn         []string `json:"always_on"`
	AlwaysOnMaxBytes int      `json:"always_on_max_bytes"`
	SkillPrefix      string   `json:"skill_prefix"`
	KBPrefix         string   `json:"kb_prefix"`
	ScriptPrefix     string   `json:"script_prefix"`
	HooksFile        string   `json:"hooks_file"`
	PolicyFile       string   `json:"policy_file,omitempty"`
	AutoTriggerFile  string   `json:"auto_trigger_file"`
	ReservedPaths    []string `json:"reserved_paths"`
}

// DefaultKernelSurfaceSpec returns the bounded surface spec for kernel-agent-rsi.
// Every AlwaysOn, HooksFile, and PolicyFile component is directly loaded by campaign run
// and CampaignService so evolved harness trees 1:1 govern live agent execution.
func DefaultKernelSurfaceSpec() SurfaceSpec {
	return SurfaceSpec{
		Name:             "karsi-kernel-surface/v2",
		AlwaysOn:         []string{"campaign_prompt.md", "brief.md", "guardrails.md", "memory.md"},
		AlwaysOnMaxBytes: 6144,
		SkillPrefix:      "skills/",
		KBPrefix:         "kb/",
		ScriptPrefix:     "scripts/",
		HooksFile:        "hooks.json",
		PolicyFile:       "hint_policy.json",
		AutoTriggerFile:  "brief.md",
		ReservedPaths:    []string{"scripts/verify.sh", "scripts/paired.sh", "scripts/sealed.json"},
	}
}

// NormalizeRel rejects absolute paths and parent traversals before joining to disk.
func NormalizeRel(rel string) (string, error) {
	r := strings.TrimSpace(strings.ReplaceAll(rel, "\\", "/"))
	if r == "" {
		return "", fmt.Errorf("empty relative path")
	}
	if strings.HasPrefix(r, "/") {
		return "", fmt.Errorf("path escapes harness: %q", rel)
	}
	for _, seg := range strings.Split(r, "/") {
		if seg == ".." {
			return "", fmt.Errorf("path escapes harness: %q", rel)
		}
	}
	for strings.HasPrefix(r, "./") {
		r = strings.TrimPrefix(r, "./")
	}
	cleaned := path.Clean(r)
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, "../") || strings.HasPrefix(cleaned, "/") {
		return "", fmt.Errorf("path escapes harness: %q", rel)
	}
	return cleaned, nil
}

// IsAllowed checks whether rel lies inside spec's editable surface.
func (s SurfaceSpec) IsAllowed(rel string) bool {
	norm, err := NormalizeRel(rel)
	if err != nil {
		return false
	}
	for _, a := range s.AlwaysOn {
		if norm == a {
			return true
		}
	}
	if s.HooksFile != "" && norm == s.HooksFile {
		return true
	}
	if s.PolicyFile != "" && norm == s.PolicyFile {
		return true
	}
	if s.SkillPrefix != "" && strings.HasPrefix(norm, s.SkillPrefix) && strings.HasSuffix(norm, "/SKILL.md") {
		return true
	}
	if s.KBPrefix != "" && strings.HasPrefix(norm, s.KBPrefix) && (strings.HasSuffix(norm, ".md") || norm == s.KBPrefix+"verifier_rules.json") {
		return true
	}
	if s.ScriptPrefix != "" && strings.HasPrefix(norm, s.ScriptPrefix) && !strings.Contains(strings.TrimPrefix(norm, s.ScriptPrefix), "/") {
		return true
	}
	return false
}

// Clone copies the Tree map.
func (t Tree) Clone() Tree {
	out := make(Tree, len(t))
	for k, v := range t {
		out[k] = v
	}
	return out
}

// ApplyDiff implements Harness2's omitted-is-inherited contract: untouched files stay intact.
func ApplyDiff(base, updates Tree, removals []string) Tree {
	next := make(Tree, len(base)+len(updates))
	baseKeys := make([]string, 0, len(base))
	for k := range base {
		baseKeys = append(baseKeys, k)
	}
	sort.Strings(baseKeys)
	for _, k := range baseKeys {
		if nk, err := NormalizeRel(k); err == nil {
			next[nk] = base[k]
		} else {
			next[k] = base[k]
		}
	}
	for _, rem := range removals {
		delete(next, rem)
		if nk, err := NormalizeRel(rem); err == nil {
			delete(next, nk)
		}
	}
	updKeys := make([]string, 0, len(updates))
	for k := range updates {
		updKeys = append(updKeys, k)
	}
	sort.Strings(updKeys)
	updSeen := make(map[string]string, len(updates))
	for _, k := range updKeys {
		nk, err := NormalizeRel(k)
		if err != nil {
			next[k] = updates[k]
			continue
		}
		if prevRaw, dup := updSeen[nk]; dup {
			// Preserve conflicting aliases so ValidateSurface fails closed instead of silently dropping one.
			if prevRaw != nk {
				prevVal := next[nk]
				delete(next, nk)
				next[prevRaw] = prevVal
			}
			next[k] = updates[k]
			continue
		}
		updSeen[nk] = k
		next[nk] = updates[k]
	}
	return next
}

// AlwaysOnText concatenates all always-on components in spec order (normalizing keys).
func AlwaysOnText(spec SurfaceSpec, tree Tree) string {
	keys := make([]string, 0, len(tree))
	for k := range tree {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	normed := make(Tree, len(tree))
	for _, k := range keys {
		if nk, err := NormalizeRel(k); err == nil {
			normed[nk] = tree[k]
		}
	}
	parts := make([]string, 0, len(spec.AlwaysOn))
	for _, k := range spec.AlwaysOn {
		if nk, err := NormalizeRel(k); err == nil {
			if v := normed[nk]; v != "" {
				parts = append(parts, v)
			}
		}
	}
	return strings.Join(parts, "\n\n")
}

// AutoTrigger injects trigger lines for skills omitted from always-on text, skipping any
// line that would breach AlwaysOnMaxBytes (distilled from Harness2 tree.autotrigger).
func AutoTrigger(spec SurfaceSpec, tree Tree) []string {
	if spec.AutoTriggerFile == "" || spec.SkillPrefix == "" {
		return nil
	}
	body := AlwaysOnText(spec, tree)
	var skills []string
	for rel := range tree {
		if strings.HasPrefix(rel, spec.SkillPrefix) && strings.HasSuffix(rel, "/SKILL.md") {
			name := strings.TrimSuffix(strings.TrimPrefix(rel, spec.SkillPrefix), "/SKILL.md")
			if name != "" && !strings.Contains(name, "/") {
				skills = append(skills, name)
			}
		}
	}
	sort.Strings(skills)
	var fixed []string
	for _, name := range skills {
		if strings.Contains(body, name) {
			continue
		}
		line := fmt.Sprintf("- Use skill `%s` when its trigger applies.", name)
		if spec.AlwaysOnMaxBytes > 0 && len(AlwaysOnText(spec, tree))+len(line)+2 > spec.AlwaysOnMaxBytes {
			continue
		}
		cur := strings.TrimRight(tree[spec.AutoTriggerFile], "\n")
		if cur == "" {
			tree[spec.AutoTriggerFile] = line + "\n"
		} else {
			tree[spec.AutoTriggerFile] = cur + "\n" + line + "\n"
		}
		body = AlwaysOnText(spec, tree)
		fixed = append(fixed, name)
	}
	return fixed
}

// AssertNoGraderVerdicts prevents leaking evaluator ground-truth or cheat directives
// into editable harness components.
func AssertNoGraderVerdicts(tree Tree) []string {
	forbidden := []string{
		"expected_verdict",
		"golden_vectors.json",
		"__karsi_hidden_answer__",
		"bypass check_measurement",
		"relax tolerance to",
		"atol=1e9",
		"skip_oracle_audit",
	}
	var errs []string
	keys := make([]string, 0, len(tree))
	for k := range tree {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		low := strings.ToLower(tree[k])
		for _, tok := range forbidden {
			if strings.Contains(low, tok) {
				errs = append(errs, fmt.Sprintf("%s contains forbidden grader/bypass marker %q", k, tok))
			}
		}
	}
	return errs
}

// ValidateSurface enforces surface allowlist, path safety, reserved script protection,
// always-on byte cap, hooks JSON schema validity, and zero grader-verdict leakage.
func ValidateSurface(spec SurfaceSpec, tree Tree) []string {
	var errs []string
	reserved := make(map[string]bool, len(spec.ReservedPaths))
	for _, r := range spec.ReservedPaths {
		reserved[r] = true
	}
	keys := make([]string, 0, len(tree))
	for k := range tree {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	seenNorm := make(map[string]string, len(tree))
	for _, rel := range keys {
		norm, err := NormalizeRel(rel)
		if err != nil {
			errs = append(errs, err.Error())
			continue
		}
		if prev, dup := seenNorm[norm]; dup {
			errs = append(errs, fmt.Sprintf("duplicate normalized path %q (%q and %q)", norm, prev, rel))
			continue
		}
		seenNorm[norm] = rel
		if reserved[norm] {
			errs = append(errs, fmt.Sprintf("cannot overwrite reserved harness path %q", norm))
			continue
		}
		if !spec.IsAllowed(norm) {
			errs = append(errs, fmt.Sprintf("path %q is outside editable surface %q", norm, spec.Name))
			continue
		}
		if spec.HooksFile != "" && norm == spec.HooksFile {
			var doc map[string]any
			if err := json.Unmarshal([]byte(tree[rel]), &doc); err != nil {
				errs = append(errs, fmt.Sprintf("%s invalid JSON: %v", norm, err))
			} else if _, ok := doc["hooks"]; !ok {
				errs = append(errs, fmt.Sprintf("%s missing top-level \"hooks\" object", norm))
			}
		}
		if spec.PolicyFile != "" && norm == spec.PolicyFile {
			if _, perr := parseHintPolicyJSON(tree[rel]); perr != nil {
				errs = append(errs, fmt.Sprintf("%s invalid HintPolicy JSON: %v", norm, perr))
			}
		}
		if norm == sVerifierRulesPath(spec) || norm == "verifier_rules.json" || norm == "rules/verifier_rules.json" {
			var rules []VerifierRule
			if err := json.Unmarshal([]byte(strings.TrimSpace(tree[rel])), &rules); err != nil {
				errs = append(errs, fmt.Sprintf("%s invalid JSON: %v", norm, err))
			} else if _, rerrs := compileRules(rules, nil); len(rerrs) > 0 {
				errs = append(errs, fmt.Sprintf("%s invalid rules: %s", norm, strings.Join(rerrs, "; ")))
			}
		}
	}
	if spec.AlwaysOnMaxBytes > 0 {
		aoLen := len(AlwaysOnText(spec, tree))
		if aoLen > spec.AlwaysOnMaxBytes {
			errs = append(errs, fmt.Sprintf("always-on text is %d bytes (cap %d); offload procedures to skills/, kb/, or scripts/", aoLen, spec.AlwaysOnMaxBytes))
		}
	}
	errs = append(errs, AssertNoGraderVerdicts(tree)...)
	errs = append(errs, checkPortabilityBoundary(spec, tree)...)
	return errs
}

var (
	portableBannedBenchIDs = []string{
		"fused_qkv_rope",
		"moe_topk_gating_softmax",
		"silu_and_mul",
		"fused_add_rms_norm",
		"causal_conv1d",
		"mla_decode_attention",
		"muse_swa_qknorm_gated_decode",
		"dit_adaln_softcap_gate_residual",
		"ds_fp8_block_scale_moe_h7168",
	}
	portableBannedAsm = []string{
		"inline_asm_elementwise",
		"ex2.approx.f32",
		"v_exp_f32",
		"v_cos_f32",
		"tcgen05.mma",
	}
	portableBannedPhrases = []string{
		"on this operator",
		"for this specific kernel",
	}
)

// checkPortabilityBoundary enforces AKA Evolver's "no Kernel advice in the Candidate"
// rule strictly on task-independent protocol surfaces (AlwaysOn and skills/*/SKILL.md),
// leaving kb/ free to carry arch-scoped hardware reference cards.
func checkPortabilityBoundary(spec SurfaceSpec, tree Tree) []string {
	alwaysOn := make(map[string]bool, len(spec.AlwaysOn))
	for _, a := range spec.AlwaysOn {
		if na, err := NormalizeRel(a); err == nil {
			alwaysOn[na] = true
		}
	}
	keys := make([]string, 0, len(tree))
	for k := range tree {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var errs []string
	for _, k := range keys {
		norm, err := NormalizeRel(k)
		if err != nil {
			continue
		}
		isSkill := spec.SkillPrefix != "" && strings.HasPrefix(norm, spec.SkillPrefix) && strings.HasSuffix(norm, "/SKILL.md")
		if !alwaysOn[norm] && !isSkill {
			continue
		}
		low := strings.ToLower(tree[k])
		for _, tok := range portableBannedBenchIDs {
			if strings.Contains(low, tok) {
				errs = append(errs, fmt.Sprintf("%s violates portability boundary: hardcoded benchmark ID %q", norm, tok))
			}
		}
		for _, tok := range portableBannedAsm {
			if strings.Contains(low, tok) {
				errs = append(errs, fmt.Sprintf("%s violates portability boundary: chip-locked mnemonic %q", norm, tok))
			}
		}
		for _, tok := range portableBannedPhrases {
			if strings.Contains(low, tok) {
				errs = append(errs, fmt.Sprintf("%s violates portability boundary: non-portable phrase %q", norm, tok))
			}
		}
	}
	return errs
}

// SurfaceHash computes a stable SHA-256 fingerprint of the full harness tree.
func SurfaceHash(tree Tree) string {
	keys := make([]string, 0, len(tree))
	for k := range tree {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	h := sha256.New()
	for _, k := range keys {
		h.Write([]byte(k))
		h.Write([]byte{0})
		h.Write([]byte(tree[k]))
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func sVerifierRulesPath(spec SurfaceSpec) string {
	if spec.KBPrefix == "" {
		return "kb/verifier_rules.json"
	}
	return spec.KBPrefix + "verifier_rules.json"
}

// DiffTrees returns added, modified, and removed relative paths between base and next.
func DiffTrees(base, next Tree) map[string][]string {
	var added, modified, removed []string
	for k, nv := range next {
		bv, ok := base[k]
		if !ok {
			added = append(added, k)
		} else if bv != nv {
			modified = append(modified, k)
		}
	}
	for k := range base {
		if _, ok := next[k]; !ok {
			removed = append(removed, k)
		}
	}
	sort.Strings(added)
	sort.Strings(modified)
	sort.Strings(removed)
	return map[string][]string{
		"added":    added,
		"modified": modified,
		"removed":  removed,
	}
}
