#!/bin/sh
# arch_lint.sh - Zero-Python architecture boundary enforcer for kernel-agent-rsi.
# Reads docs/arch-contract.json and enforces rules A1-A10.
#
# Usage:
#   ./scripts/arch_lint.sh [repo_root]
#   ./scripts/arch_lint.sh --selftest

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DEFAULT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

# Extract JSON string array values for a top-level or nested key using awk.
json_str_array() {
  file="$1"
  key="$2"
  awk -v k="\"$key\"" '
    $0 ~ k"[[:space:]]*:[[:space:]]*\\[" { in_arr = 1; line = $0; sub(/.*\[/, "", line); if (line ~ /\]/) { sub(/\].*/, "", line); in_arr = 0 } print line; next }
    in_arr {
      line = $0
      if (line ~ /\]/) { sub(/\].*/, "", line); in_arr = 0 }
      print line
    }
  ' "$file" | grep -oE '"[^"]+"' | sed 's/^"//; s/"$//'
}

# Print "<pkg> <layer_num>" for every package listed in docs/arch-contract.json "layers".
json_layers() {
  file="$1"
  awk '
    /"layers"[[:space:]]*:/ { in_layers = 1; next }
    in_layers && /^[[:space:]]*\}[[:space:]]*,?[[:space:]]*$/ && layer == "" { in_layers = 0; next }
    in_layers && /"L[0-9]+"[[:space:]]*:[[:space:]]*\[/ {
      match($0, /"L([0-9]+)"/)
      lvl = substr($0, RSTART + 2, RLENGTH - 3)
      layer = lvl
      rest = $0
      sub(/.*\[/, "", rest)
      if (rest ~ /\]/) { sub(/\].*/, "", rest); print_items(rest, layer); layer = "" }
      else { print_items(rest, layer) }
      next
    }
    in_layers && layer != "" {
      rest = $0
      if (rest ~ /\]/) { sub(/\].*/, "", rest); print_items(rest, layer); layer = "" }
      else { print_items(rest, layer) }
    }
    function print_items(s, l,    arr, n, i, tok) {
      n = split(s, arr, "\"")
      for (i = 2; i <= n; i += 2) {
        tok = arr[i]
        if (tok != "") print tok " " l
      }
    }
  ' "$file"
}

run_lint() {
  root="$1"
  contract="$root/docs/arch-contract.json"
  fails=0

  if [ ! -f "$contract" ]; then
    echo "FAIL [A0 missing-contract] $contract not found"
    echo "SUMMARY: fails=1"
    return 1
  fi

  mod=$(grep -oE '"module"[[:space:]]*:[[:space:]]*"[^"]+"' "$contract" | head -n 1 | sed 's/.*:[[:space:]]*"//; s/"$//')
  if [ -z "$mod" ]; then
    echo "FAIL [A0 invalid-contract] module missing in $contract"
    echo "SUMMARY: fails=1"
    return 1
  fi

  tmp_layers=$(mktemp "${TMPDIR:-/tmp}/karsi-arch-layers-XXXXXX")
  tmp_deps=$(mktemp "${TMPDIR:-/tmp}/karsi-arch-deps-XXXXXX")
  tmp_files=$(mktemp "${TMPDIR:-/tmp}/karsi-arch-files-XXXXXX")
  trap 'rm -f "$tmp_layers" "$tmp_deps" "$tmp_files"' EXIT INT TERM

  json_layers "$contract" > "$tmp_layers"
  if [ -d "$root/internal" ] || [ -d "$root/cmd" ]; then
    : > "$tmp_files"
    [ -d "$root/internal" ] && find "$root/internal" -name '*.go' -not -name '*_test.go' >> "$tmp_files"
    [ -d "$root/cmd" ] && find "$root/cmd" -name '*.go' -not -name '*_test.go' >> "$tmp_files"
    sort -o "$tmp_files" "$tmp_files"
  else
    : > "$tmp_files"
  fi

  # A1: Lower-triangular L0->L4 dependency check & complete registration.
  if [ ! -s "$tmp_layers" ]; then # awk would take the dependencies for the layers and find nothing wrong
    echo "FAIL [A1 no-layers] read no package from \"layers\" in $contract (one list per line)"
    fails=$((fails + 1))
  elif (cd "$root" && go list -f '{{.ImportPath}} -> {{range .Imports}}{{.}} {{end}}' ./internal/... ./cmd/... > "$tmp_deps" 2>/dev/null); then
    if ! a1_out=$(awk -v mod="$mod" '
      NR == FNR { lvl[$1] = $2; next }
      {
        src = $1
        sub("^" mod "/", "", src)
        if (!(src in lvl)) {
          print "FAIL [A1 unregistered-pkg] " src " is not declared in docs/arch-contract.json layers"
          next
        }
        sl = lvl[src] + 0
        for (i = 3; i <= NF; i++) {
          dst = $i
          if (index(dst, mod "/") != 1) continue
          sub("^" mod "/", "", dst)
          if (!(dst in lvl)) continue
          dl = lvl[dst] + 0
          if (dl > sl) {
            print "FAIL [A1 layer-violation] " src " (L" sl ") imports " dst " (L" dl ")"
          }
        }
      }
    ' "$tmp_layers" "$tmp_deps"); then
      a1_out="FAIL [A1 check-stopped] awk could not compare the packages with the layers"
    fi
    if [ -n "$a1_out" ]; then
      printf '%s\n' "$a1_out"
      n_a1=$(printf '%s\n' "$a1_out" | grep -c '^FAIL ' || true)
      fails=$((fails + n_a1))
    else
      echo "PASS [A1 lower-triangular-layers]"
    fi
  else
    echo "FAIL [A1 go-list-failed] could not inspect package graph in $root"
    fails=$((fails + 1))
  fi

  # Helper: match relative path against a newline-separated allowlist (dir or exact file).
  in_allowlist() {
    target="$1"
    list="$2"
    [ -n "$list" ] || return 1
    for entry in $list; do
      case "$target" in
        "$entry"|"$entry"/*) return 0 ;;
      esac
    done
    return 1
  }

  # A2: Single outbound HTTP gate inside internal/ (from docs/arch-contract.json http_allowlist).
  http_allow=$(json_str_array "$contract" "http_allowlist")
  [ -n "$http_allow" ] || http_allow="internal/gateway"
  a2_bad=0
  if [ -s "$tmp_files" ]; then
    while IFS= read -r f; do
      rel="${f#"$root"/}"
      if in_allowlist "$rel" "$http_allow"; then continue; fi
      if grep -qE '(^[[:space:]]*|import[[:space:]]+([A-Za-z_][A-Za-z0-9_]*[[:space:]]+)?|[(;][[:space:]]*([A-Za-z_][A-Za-z0-9_]*[[:space:]]+)?)"net/http"|/chat/completions' "$f"; then
        echo "FAIL [A2 direct-http] $rel must route HTTP/LLM calls through internal/gateway"
        a2_bad=$((a2_bad + 1))
      fi
    done < "$tmp_files"
  fi
  if [ "$a2_bad" -eq 0 ]; then
    echo "PASS [A2 single-http-gate]"
  else
    fails=$((fails + a2_bad))
  fi

  # A3: Canonical probe boundary (from docs/arch-contract.json probe_exec_allowlist).
  probe_allow=$(json_str_array "$contract" "probe_exec_allowlist")
  [ -n "$probe_allow" ] || probe_allow="internal/probe"
  a3_bad=0
  if [ -s "$tmp_files" ]; then
    while IFS= read -r f; do
      rel="${f#"$root"/}"
      if in_allowlist "$rel" "$probe_allow"; then continue; fi
      if grep -nE 'exec\.Command(Context)?\([^)]*"(nvidia-smi|rocm-smi|mx-smi|vm_stat)"|Command:[[:space:]]*\[\]string\{[^}]*"(nvidia-smi|rocm-smi|mx-smi|vm_stat)"|os\.ReadFile\("/proc/(meminfo|loadavg)"\)' "$f" >/dev/null 2>&1; then
        echo "FAIL [A3 direct-probe-exec] $rel executes SMI or reads /proc/vm_stat outside internal/probe"
        a3_bad=$((a3_bad + 1))
      fi
    done < "$tmp_files"
  fi
  if [ "$a3_bad" -eq 0 ]; then
    echo "PASS [A3 single-probe-boundary]"
  else
    fails=$((fails + a3_bad))
  fi

  # A4: Canonical PGID process isolation (from docs/arch-contract.json pgid_allowlist).
  pgid_allow=$(json_str_array "$contract" "pgid_allowlist")
  [ -n "$pgid_allow" ] || pgid_allow="internal/proc internal/verify internal/adapter/resident.go internal/runner/runner.go"
  a4_bad=0
  if [ -s "$tmp_files" ]; then
    while IFS= read -r f; do
      rel="${f#"$root"/}"
      if in_allowlist "$rel" "$pgid_allow"; then continue; fi
      if grep -qE 'Setpgid:|syscall\.Kill\(-' "$f"; then
        echo "FAIL [A4 adhoc-pgid] $rel must reuse internal/proc.RunIsolated or KillGroup"
        a4_bad=$((a4_bad + 1))
      fi
    done < "$tmp_files"
  fi
  if [ "$a4_bad" -eq 0 ]; then
    echo "PASS [A4 single-pgid-primitive]"
  else
    fails=$((fails + a4_bad))
  fi

  # A5: Zero orphan internal/* packages (each must have >=1 non-test importer in internal/ or cmd/).
  if [ -s "$tmp_deps" ]; then
    a5_out=$(awk -v mod="$mod" '
      {
        src = $1
        sub("^" mod "/", "", src)
        if (src ~ /^internal\//) {
          pkgs[src] = 1
        }
        for (i = 3; i <= NF; i++) {
          dst = $i
          if (index(dst, mod "/internal/") == 1) {
            sub("^" mod "/", "", dst)
            if (dst != src) used[dst] = 1
          }
        }
      }
      END {
        for (p in pkgs) {
          if (!(p in used)) {
            print "FAIL [A5 orphan-package] " p " has 0 non-test production importers"
          }
        }
      }
    ' "$tmp_deps" | sort)
    if [ -n "$a5_out" ]; then
      printf '%s\n' "$a5_out"
      n_a5=$(printf '%s\n' "$a5_out" | grep -c '^FAIL ' || true)
      fails=$((fails + n_a5))
    else
      echo "PASS [A5 zero-orphan-packages]"
    fi
  fi

  # A6: Every cmd/* directory must be built in Makefile build target.
  a6_bad=0
  if [ -d "$root/cmd" ] && [ -f "$root/Makefile" ]; then
    for d in "$root"/cmd/*; do
      [ -d "$d" ] || continue
      name=$(basename -- "$d")
      if ! grep -qE "./cmd/${name}([[:space:]]|$)" "$root/Makefile"; then
        echo "FAIL [A6 missing-cli-build] cmd/$name is not built in Makefile"
        a6_bad=$((a6_bad + 1))
      fi
    done
  fi
  if [ "$a6_bad" -eq 0 ]; then
    echo "PASS [A6 cli-build-coverage]"
  else
    fails=$((fails + a6_bad))
  fi

  # A7: Single os/exec boundary inside internal/ (from docs/arch-contract.json exec_allowlist).
  exec_allow=$(json_str_array "$contract" "exec_allowlist")
  [ -n "$exec_allow" ] || exec_allow="internal/proc internal/verify internal/adapter/resident.go internal/runner/runner.go"
  a7_bad=0
  if [ -s "$tmp_files" ]; then
    while IFS= read -r f; do
      rel="${f#"$root"/}"
      if in_allowlist "$rel" "$exec_allow"; then continue; fi
      if grep -qE '(^[[:space:]]*|import[[:space:]]+([A-Za-z_][A-Za-z0-9_]*[[:space:]]+)?|[(;][[:space:]]*([A-Za-z_][A-Za-z0-9_]*[[:space:]]+)?)"os/exec"' "$f"; then
        echo "FAIL [A7 direct-exec] $rel imports os/exec outside allowlist; route subprocesses through internal/proc.RunIsolated"
        a7_bad=$((a7_bad + 1))
      fi
    done < "$tmp_files"
  fi
  if [ "$a7_bad" -eq 0 ]; then
    echo "PASS [A7 single-exec-boundary]"
  else
    fails=$((fails + a7_bad))
  fi

  # A9: Single file-lock, slot-lock, and atomic-write home (no ad-hoc flock/temp-rename outside internal/proc,
  # and no GPU/profile device slot locking outside internal/proc and internal/scheduler). LockDevice only takes the
  # lock: it writes no receipt and runs no preflight, so only the files in lock_device_allowlist may call it. A
  # package in gpu_job_packages starts programs that use the GPU, so a file there that runs one must Submit it.
  lock_device_allow=$(json_str_array "$contract" "lock_device_allowlist")
  gpu_job_pkgs=$(json_str_array "$contract" "gpu_job_packages")
  a9_bad=0
  if [ -s "$tmp_files" ]; then
    while IFS= read -r f; do
      rel="${f#"$root"/}"
      case "$rel" in
        internal/proc/*) continue ;;
      esac
      case "$rel" in
        internal/scheduler/*) ;;
        *)
          if grep -qE 'proc\.LockSlot(WithWaitLimit)?\(' "$f"; then
            echo "FAIL [A9 scheduler-slot-bypass] $rel must acquire GPU/profile device slots through internal/scheduler"
            a9_bad=$((a9_bad + 1))
          fi
          if grep -qE '(scheduler|adapter)\.LockDevice(WithTimeout)?\(' "$f" && ! in_allowlist "$rel" "$lock_device_allow"; then
            echo "FAIL [A9 lock-without-receipt] $rel must run GPU work through scheduler.Submit; LockDevice skips the preflight and the receipt"
            a9_bad=$((a9_bad + 1))
          fi
          if [ -n "$gpu_job_pkgs" ] && in_allowlist "$rel" "$gpu_job_pkgs" && grep -qE 'proc\.RunIsolated\(' "$f" && ! grep -qE '\.Submit\(' "$f"; then
            echo "FAIL [A9 unlocked-gpu-command] $rel starts a GPU program and never calls scheduler.Submit"
            a9_bad=$((a9_bad + 1))
          fi
          ;;
      esac
      if grep -qE 'syscall\.Flock\(' "$f"; then
        echo "FAIL [A9 adhoc-file-write] $rel must lock through internal/proc.LockFile or TryLockFile"
        a9_bad=$((a9_bad + 1))
      fi
      # writeVerified reads the bytes back before the rename, and gpu_exec publishes what a subprocess wrote.
      if [ "$rel" != "internal/search/campaign_lifecycle.go" ] && [ "$rel" != "internal/adapter/gpu_exec.go" ] && grep -qE 'os\.Rename\((tmp|tmpName|tmpPath|tmp\.Name\(\)|tmpFile\.Name\(\)),' "$f"; then
        echo "FAIL [A9 adhoc-file-write] $rel must write through internal/proc.WriteFileAtomic"
        a9_bad=$((a9_bad + 1))
      fi
    done < "$tmp_files"
  fi
  if [ "$a9_bad" -eq 0 ]; then
    echo "PASS [A9 single-file-write-boundary]"
  else
    fails=$((fails + a9_bad))
  fi

  # A10: Positive examples are stored only by store.PromoteGain, which demands a confirmed, reviewed gain.
  a10_bad=0
  if [ -s "$tmp_files" ]; then
    while IFS= read -r f; do
      rel="${f#"$root"/}"
      case "$rel" in
        internal/store/*) pat='(Save|Admit)SlowFastPair\(' ;;
        internal/datarsi/online_curate.go) pat='(Save|Admit)SlowFastPair\(|INSERT[^"`]*(slow_fast_pairs|experience_edges)' ;;
        *) pat='(Save|Admit)SlowFastPair\(|INSERT[^"`]*(slow_fast_pairs|experience_edges)|Section:[[:space:]]*"(win|verified-evidence)"|"Verified gain \[|"Evidence %s drove ' ;;
      esac
      if grep -qE "$pat" "$f"; then
        echo "FAIL [A10 promotion-bypass] $rel must store positive examples through internal/store PromoteGain"
        a10_bad=$((a10_bad + 1))
      fi
    done < "$tmp_files"
  fi
  if [ "$a10_bad" -eq 0 ]; then
    echo "PASS [A10 single-promotion-path]"
  else
    fails=$((fails + a10_bad))
  fi

  # A8: Frozen package import isolation (prevent new callers of frozen packages).
  frozen_pkgs=$(json_str_array "$contract" "frozen_packages")
  if [ -n "$frozen_pkgs" ] && [ -s "$tmp_deps" ]; then
    tmp_frozen=$(mktemp "${TMPDIR:-/tmp}/karsi-arch-frozen-XXXXXX")
    awk '
      /"frozen_importers_allowlist"[[:space:]]*:/ { in_blk = 1; next }
      in_blk && /^[[:space:]]*\}[[:space:]]*,?[[:space:]]*$/ && cur == "" { in_blk = 0; next }
      in_blk && /"[^"]+"[[:space:]]*:[[:space:]]*\[/ {
        match($0, /"[^"]+"/)
        cur = substr($0, RSTART + 1, RLENGTH - 2)
        rest = $0
        sub(/.*\[/, "", rest)
        if (rest ~ /\]/) { sub(/\].*/, "", rest); emit(cur, rest); cur = "" }
        else { emit(cur, rest) }
        next
      }
      in_blk && cur != "" {
        rest = $0
        if (rest ~ /\]/) { sub(/\].*/, "", rest); emit(cur, rest); cur = "" }
        else { emit(cur, rest) }
      }
      function emit(pkg, s,    arr, n, i, tok) {
        n = split(s, arr, "\"")
        for (i = 2; i <= n; i += 2) {
          tok = arr[i]
          if (tok != "") print pkg " " tok
        }
      }
    ' "$contract" > "$tmp_frozen"
    for fp in $frozen_pkgs; do
      echo "FROZEN $fp" >> "$tmp_frozen"
    done
    a8_out=$(awk -v mod="$mod" '
      NR == FNR {
        if ($1 == "FROZEN") frozen[$2] = 1
        else allow[$1 SUBSEP $2] = 1
        next
      }
      {
        src = $1
        sub("^" mod "/", "", src)
        for (i = 3; i <= NF; i++) {
          dst = $i
          if (index(dst, mod "/") != 1) continue
          sub("^" mod "/", "", dst)
          if (dst == src) continue
          if ((dst in frozen) && !((dst SUBSEP src) in allow)) {
            print "FAIL [A8 frozen-package-isolation] " src " imports frozen package " dst "; route external agent flows through internal/search.CampaignService or internal/mcp.Server instead"
          }
        }
      }
    ' "$tmp_frozen" "$tmp_deps" | sort)
    rm -f "$tmp_frozen"
    if [ -n "$a8_out" ]; then
      printf '%s\n' "$a8_out"
      n_a8=$(printf '%s\n' "$a8_out" | grep -c '^FAIL ' || true)
      fails=$((fails + n_a8))
    else
      echo "PASS [A8 frozen-package-isolation]"
    fi
  else
    echo "PASS [A8 frozen-package-isolation]"
  fi

  rm -f "$tmp_layers" "$tmp_deps" "$tmp_files"
  trap - EXIT INT TERM

  echo "ARCH_LINT_SUMMARY: fails=$fails"
  [ "$fails" -eq 0 ]
}

run_selftest() {
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/karsi-arch-st-XXXXXX")
  trap 'rm -rf "$tmp"' EXIT INT TERM

  bad="$tmp/bad"
  mkdir -p "$bad/docs" "$bad/internal/probe" "$bad/internal/search" "$bad/internal/adapter" "$bad/internal/orphan" "$bad/internal/frozen" "$bad/cmd/app" "$bad/cmd/extra"
  printf 'module example.com/demo\n\ngo 1.24\n' > "$bad/go.mod"
  cat > "$bad/docs/arch-contract.json" <<'EOF'
{
  "module": "example.com/demo",
  "layers": {
    "L0": ["internal/probe", "internal/orphan"],
    "L1": ["internal/adapter"],
    "L2": ["internal/frozen"],
    "L3": ["internal/search"],
    "L4": ["cmd/app", "cmd/extra"]
  },
  "gpu_job_packages": ["internal/orphan"],
  "frozen_packages": ["internal/frozen"],
  "frozen_importers_allowlist": {
    "internal/frozen": ["cmd/app"]
  }
}
EOF
  printf 'package probe\nimport _ "example.com/demo/internal/search"\n' > "$bad/internal/probe/p.go"
  printf 'package frozen\nfunc Legacy(){ db.SaveSlowFastPair(ctx, p) }\n' > "$bad/internal/frozen/f.go"
  printf 'package search\nimport ("net/http"; _ "example.com/demo/internal/frozen")\nvar _ = http.MethodGet\nvar _ = struct{ Section string }{Section: "verified-evidence"}\n' > "$bad/internal/search/s.go"
  printf 'package adapter\nimport ("os/exec"; "syscall")\nfunc f(){ _ = exec.Command("nvidia-smi"); _ = syscall.Kill(-1, 9); _ = syscall.Flock(1, syscall.LOCK_EX); proc.LockSlot(nil, "slot-0") }\n' > "$bad/internal/adapter/a.go"
  printf 'package orphan\nfunc X(){ proc.RunIsolated(ctx, o); scheduler.LockDevice(ctx, 0) }\n' > "$bad/internal/orphan/o.go"
  printf 'package main\nimport ("os/exec"; _ "example.com/demo/internal/search"; _ "example.com/demo/internal/frozen")\nfunc main(){ _ = exec.Command("true") }\n' > "$bad/cmd/app/main.go"
  printf 'package main\nfunc main(){}\n' > "$bad/cmd/extra/main.go"
  printf 'build:\n\tgo build ./cmd/app\n' > "$bad/Makefile"

  bad_out=$(run_lint "$bad" 2>&1 || true) # best-effort: this fixture must fail, and the markers below say how
  st_fail=0
  for m in "FAIL [A1 layer-violation]" "FAIL [A2 direct-http]" "FAIL [A3 direct-probe-exec]" "FAIL [A4 adhoc-pgid]" "FAIL [A5 orphan-package]" "FAIL [A6 missing-cli-build]" "FAIL [A7 direct-exec]" "FAIL [A8 frozen-package-isolation]" "FAIL [A9 adhoc-file-write]" "FAIL [A9 scheduler-slot-bypass]" "FAIL [A9 lock-without-receipt]" "FAIL [A9 unlocked-gpu-command]" "FAIL [A10 promotion-bypass]"; do
    if ! printf '%s\n' "$bad_out" | grep -qF "$m"; then
      echo "SELFTEST FAIL: expected '$m'"
      echo "$bad_out"
      st_fail=1
    fi
  done

  good="$tmp/good"
  mkdir -p "$good/docs" "$good/internal/probe" "$good/internal/gateway" "$good/cmd/app"
  printf 'module example.com/demo\n\ngo 1.24\n' > "$good/go.mod"
  cat > "$good/docs/arch-contract.json" <<'EOF'
{
  "module": "example.com/demo",
  "layers": {
    "L0": ["internal/probe"],
    "L2": ["internal/gateway"],
    "L4": ["cmd/app"]
  }
}
EOF
  printf 'package probe\nfunc OK() {}\n' > "$good/internal/probe/p.go"
  printf 'package gateway\nimport ("net/http"; _ "example.com/demo/internal/probe")\nvar _ = http.MethodGet\n' > "$good/internal/gateway/g.go"
  printf 'package main\nimport _ "example.com/demo/internal/gateway"\nfunc main(){}\n' > "$good/cmd/app/main.go"
  printf 'build:\n\tgo build ./cmd/app\n' > "$good/Makefile"

  good_out=$(run_lint "$good" 2>&1) || {
    echo "SELFTEST FAIL: good fixture should exit 0"
    echo "$good_out"
    st_fail=1
  }
  if ! printf '%s\n' "$good_out" | grep -qF "ARCH_LINT_SUMMARY: fails=0"; then
    echo "SELFTEST FAIL: good fixture expected fails=0"
    echo "$good_out"
    st_fail=1
  fi

  # A layer table on one line is valid JSON that the line parser cannot read. It must be a failure and no
  # empty table, because an empty table permits each import.
  flat="$tmp/flat"
  mkdir -p "$flat/docs" "$flat/internal/probe"
  printf 'module example.com/demo\n\ngo 1.24\n' > "$flat/go.mod"
  printf '{"module": "example.com/demo", "layers": {"L0": ["internal/probe"]}}\n' > "$flat/docs/arch-contract.json"
  printf 'package probe\nfunc OK() {}\n' > "$flat/internal/probe/p.go"
  if flat_out=$(run_lint "$flat" 2>&1); then
    echo "SELFTEST FAIL: a layer table that cannot be read should exit 1"
    st_fail=1
  fi
  if ! printf '%s\n' "$flat_out" | grep -qF "FAIL [A1 no-layers]"; then
    echo "SELFTEST FAIL: expected 'FAIL [A1 no-layers]' for a layer table on one line"
    echo "$flat_out"
    st_fail=1
  fi

  if ! printf '%s\n' "$bad_out" | grep -qF "FAIL [A10 promotion-bypass] internal/search/s.go"; then
    echo "SELFTEST FAIL: expected A10 to catch verified-evidence bypass in internal/search/s.go"
    echo "$bad_out"
    st_fail=1
  fi
  if ! printf '%s\n' "$bad_out" | grep -qF "FAIL [A7 direct-exec] cmd/app/main.go"; then
    echo "SELFTEST FAIL: expected A7 to catch cmd/app/main.go os/exec import"
    echo "$bad_out"
    st_fail=1
  fi
  if [ "$st_fail" -eq 0 ]; then
    echo "arch_lint selftest OK (A1-A10 bad samples caught, good fixture clean)"
    return 0
  fi
  return 1
}

if [ "${1:-}" = "--selftest" ]; then
  run_selftest
  exit $?
fi

run_lint "${1:-$DEFAULT_ROOT}"
