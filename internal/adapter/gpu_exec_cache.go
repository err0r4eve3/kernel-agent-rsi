package adapter

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// HarnessDigest hashes framework-owned harness files in order. Missing files are an error:
// a spec that names a harness must be able to prove which harness judged the candidate. Local Python
// files that a harness imports are hashed after the named ones.
func HarnessDigest(paths []string, baseDir string) (string, error) {
	if len(paths) == 0 {
		return "", nil
	}
	named := make([]string, len(paths))
	for i, p := range paths {
		if !filepath.IsAbs(p) && baseDir != "" {
			p = filepath.Join(baseDir, p)
		}
		named[i] = p
	}
	h := sha256.New()
	for _, p := range withPythonImports(named) {
		b, err := os.ReadFile(p)
		if err != nil {
			return "", fmt.Errorf("harness file %q: %w", p, err)
		}
		sum := sha256.Sum256(b)
		h.Write([]byte(filepath.Base(p)))
		h.Write([]byte{0})
		h.Write(sum[:])
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func checkStampKey(binaryID string, caseID int, mode string, seed int, harness string, checkCmd, refCmd, sanCmd []string) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s|%d|%s|%d|%s|", binaryID, caseID, mode, seed, harness)
	for _, a := range checkCmd {
		h.Write([]byte(a))
		h.Write([]byte{0})
	}
	h.Write([]byte{1})
	for _, a := range refCmd {
		h.Write([]byte(a))
		h.Write([]byte{0})
	}
	h.Write([]byte{2})
	for _, a := range sanCmd {
		h.Write([]byte(a))
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func oracleScopeKey(binaryID, mode, checkFP string, checkCmd, refCmd, sanCmd []string) string {
	return checkStampKey(binaryID, 0, mode, 0, checkFP, checkCmd, refCmd, sanCmd)[:16]
}

func compileCacheKey(srcSHA string, caseID int, compileCmd []string, buildFP string) string {
	h := sha256.New()
	h.Write([]byte(srcSHA))
	h.Write([]byte("|" + buildFP + "|"))
	if usesVar(compileCmd, "case") {
		h.Write([]byte(strconv.Itoa(caseID)))
	}
	h.Write([]byte("|"))
	for _, a := range compileCmd {
		h.Write([]byte(a))
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))
}

// resolveWorkCache creates a private temp cache when cacheDir is empty, else ensures cacheDir exists.
func resolveWorkCache(cacheDir, srcSHA string) (string, error) {
	workCache := cacheDir
	if workCache == "" {
		short := srcSHA
		if len(short) > 16 {
			short = short[:16]
		}
		tmp, err := os.MkdirTemp("", "karsi-cmd-cache-"+short+"-*")
		if err != nil {
			return "", err
		}
		workCache = tmp
	} else {
		if err := os.MkdirAll(workCache, 0o755); err != nil {
			return "", err
		}
		workCache, _ = filepath.Abs(workCache)
	}
	return workCache, nil
}

// reusableArtifactSig returns the artifact signature when the stamp matches both cache key and artifact.
func reusableArtifactSig(artifact, stampPath, cKey string) (string, bool) {
	if stBytes, rerr := os.ReadFile(stampPath); rerr == nil {
		parts := strings.Split(strings.TrimSpace(string(stBytes)), "\n")
		if len(parts) == 2 && parts[0] == cKey {
			if sig, serr := NativeArtifactSignature(artifact); serr == nil && sig == parts[1] {
				return sig, true
			}
		}
	}
	return "", false
}

// stampArtifact signs a freshly compiled artifact and records it for reuse.
func stampArtifact(artifact, stampPath, cKey string) (string, error) {
	sig, serr := NativeArtifactSignature(artifact)
	if serr != nil {
		return "", fmt.Errorf("compile_cmd did not produce artifact %q: %w", artifact, serr)
	}
	// best-effort: an artifact without a valid stamp is compiled again
	_ = os.WriteFile(stampPath, []byte(cKey+"\n"+sig+"\n"), 0o644)
	return sig, nil
}

func binaryIdentity(srcSHA string, nativeSig *string) string {
	if nativeSig != nil && *nativeSig != "" {
		return "native:" + *nativeSig
	}
	return srcSHA
}

// checkStampPaths returns the pass stamp and oracle sample paths for one checked case.
func checkStampPaths(dir, stampKey string) (stamp, oracle string) {
	stamp = filepath.Join(dir, "check-"+stampKey+".ok")
	return stamp, strings.TrimSuffix(stamp, ".ok") + ".oracle.json"
}

func writeCheckStamp(path string) {
	// best-effort: a case without a stamp is checked again
	_ = os.WriteFile(path, []byte(time.Now().UTC().Format(time.RFC3339)+"\n"), 0o644)
}

func refFileName(caseID int, mode string, seed int) string {
	return fmt.Sprintf("ref_case_%d_%s_seed_%d.bin", caseID, safeFileToken(mode), seed)
}
