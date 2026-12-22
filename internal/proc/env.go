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
// so TOKENIZERS_PARALLELISM and MAX_TOKENS survive.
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
	return slices.ContainsFunc(secretPatterns, func(p string) bool {
		return strings.Contains(padded, "_"+p+"_")
	})
}

// ChildEnv builds the environment of a child process: os.Environ() without credential
// variables (unless inheritSecrets), followed by the explicitly given extra entries.
func ChildEnv(inheritSecrets bool, extra []string) []string {
	allowed := map[string]bool{}
	for _, n := range strings.Split(os.Getenv(PassthroughEnv), ",") {
		allowed[strings.TrimSpace(n)] = true
	}
	var env []string
	for _, kv := range os.Environ() {
		name, _, _ := strings.Cut(kv, "=")
		if inheritSecrets || allowed[name] || !isSecretEnv(name) {
			env = append(env, kv)
		}
	}
	return append(env, extra...)
}
