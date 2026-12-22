package proc

import (
	"os"
	"slices"
	"strings"
	"sync"
)

// PassthroughEnv lists (comma separated) variable names children may inherit even if they look secret.
const PassthroughEnv = "KARSI_ENV_PASSTHROUGH"

// secretPatterns are matched against whole "_"-separated segments of a variable name,
// so TOKENIZERS_PARALLELISM and MAX_TOKENS survive. A name that ends in _KEY is secret as well.
var secretPatterns = []string{
	"API_KEY", "APIKEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "PGPASSWORD",
	"CREDENTIAL", "CREDENTIALS", "ACCESS_KEY", "PRIVATE_KEY",
}

var markedSecrets sync.Map

// MarkSecretEnv registers an extra variable name that children must not inherit by default.
func MarkSecretEnv(name string) {
	if name != "" {
		markedSecrets.Store(name, true)
	}
}

func isSecretEnv(name string) bool {
	if _, ok := markedSecrets.Load(name); ok {
		return true
	}
	padded := "_" + strings.ToUpper(name) + "_"
	return strings.HasSuffix(padded, "_KEY_") || slices.ContainsFunc(secretPatterns, func(p string) bool {
		return strings.Contains(padded, "_"+p+"_")
	})
}

// ChildEnv builds the environment of a child process: os.Environ() without credential
// variables (unless inheritSecrets), followed by the explicitly given extra entries.
func ChildEnv(inheritSecrets bool, extra []string) []string {
	kept, withheld := splitEnv()
	if inheritSecrets {
		kept = append(kept, withheld...)
	}
	return append(kept, extra...)
}

// WithheldEnv returns the "NAME=value" entries that ChildEnv(false, nil) leaves out.
func WithheldEnv() []string {
	_, withheld := splitEnv()
	return withheld
}

func splitEnv() (kept, withheld []string) {
	allowed := NameList(os.Getenv(PassthroughEnv))
	for _, kv := range os.Environ() {
		name, _, _ := strings.Cut(kv, "=")
		if allowed[name] || !isSecretEnv(name) {
			kept = append(kept, kv)
		} else {
			withheld = append(withheld, kv)
		}
	}
	return kept, withheld
}

// NameList parses a comma separated list of variable names.
func NameList(list string) map[string]bool {
	names := map[string]bool{}
	for _, n := range strings.Split(list, ",") {
		if n = strings.TrimSpace(n); n != "" {
			names[n] = true
		}
	}
	return names
}
