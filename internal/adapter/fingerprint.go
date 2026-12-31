package adapter

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
)

// fingerprint hashes the JSON form of parts; used to build cache keys.
func fingerprint(parts ...any) string {
	b, _ := json.Marshal(parts)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// Fingerprint identifies the measurement protocol behind this runner: bridge command,
// adapter file, adapter spec, harness, and the Python scripts its commands run when those import local files. Results from different fingerprints differ.
func (r *Runner) Fingerprint() (string, error) {
	parts := []any{r.BridgeCmd}
	if r.AdapterPath != "" {
		b, err := os.ReadFile(r.AdapterPath)
		if err != nil {
			return "", setupf("%w", err)
		}
		parts = append(parts, b)
	}
	specPath, raw, spec, ok := r.bridgeSpec()
	if raw != nil {
		parts = append(parts, raw)
	}
	if ok {
		harness, err := HarnessDigest(spec.HarnessFiles, filepath.Dir(specPath))
		if err != nil {
			return "", setupf("%w", err)
		}
		parts = append(parts, harness)
		sealed, _, err := SealedFiles(specPath)
		if err != nil {
			return "", setupf("%w", err)
		}
		if scripts := slices.DeleteFunc(sealed, func(p string) bool { return !isPythonFile(p) }); slices.ContainsFunc(scripts, importsLocalPython) {
			digest, err := HarnessDigest(scripts, "")
			if err != nil {
				return "", setupf("%w", err)
			}
			parts = append(parts, digest)
		}
	}
	return fingerprint(parts...), nil
}

// ExecutionFingerprint identifies the full execution protocol for baseline and T2 result caching,
// hashing all sealed spec files (including standalone scripts without local Python imports).
// Historical recording replay continues to use Fingerprint() to match pre-existing records.
func (r *Runner) ExecutionFingerprint() (string, error) {
	fp, err := r.Fingerprint()
	if err != nil {
		return "", err
	}
	specPath, _, _, ok := r.bridgeSpec()
	if ok {
		sealed, _, err := SealedFiles(specPath)
		if err != nil {
			return "", setupf("%w", err)
		}
		digest, err := HarnessDigest(sealed, "")
		if err != nil {
			return "", setupf("%w", err)
		}
		return fingerprint(fp, digest), nil
	}
	files, _ := CommandFiles(".", r.BridgeCmd)
	files = slices.DeleteFunc(files, func(p string) bool { return !isSealableScriptExt(filepath.Ext(p)) })
	if len(files) == 0 {
		return fp, nil
	}
	digest, err := HarnessDigest(files, "")
	if err != nil {
		return "", setupf("%w", err)
	}
	return fingerprint(fp, digest), nil
}

// bridgeSpec reads the `--spec` file of the bridge command, if it has one.
func (r *Runner) bridgeSpec() (path string, raw []byte, spec CmdAdapterSpec, ok bool) {
	path, _ = splitSpecArg(r.BridgeCmd)
	if path == "" {
		return "", nil, spec, false
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return path, nil, spec, false
	}
	return path, raw, spec, json.Unmarshal(raw, &spec) == nil
}
