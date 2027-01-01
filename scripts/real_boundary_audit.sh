#!/bin/sh
# real_boundary_audit.sh - Zero-Python real-boundary audit for kernel-agent-rsi.
# Usage:
#   ./scripts/real_boundary_audit.sh [repo_root]
#   ./scripts/real_boundary_audit.sh --selftest

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DEFAULT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
VERIFY_BIN_OVERRIDE=""

has_go_mod_dep() {
  gm="$1"
  [ -f "$gm" ] || return 1
  awk '
    {
      sub(/\/\/.*/, "")
      gsub(/^[[:space:]]+|[[:space:]]+$/, "")
      if ($0 == "") next
      if (in_block) {
        if ($0 == ")") { in_block = 0; next }
        if (NF >= 2 && $2 ~ /^v/) { print $1; found = 1; exit 0 }
        next
      }
      if ($0 ~ /^require[[:space:]]*\($/) { in_block = 1; next }
      if ($0 ~ /^require[[:space:]]+[^[:space:]]+[[:space:]]+v/) { print $2; found = 1; exit 0 }
    }
    END { if (!found) exit 1 }
  ' "$gm"
}

# run_go_gate runs ./scripts with the given flags and adds its FAIL lines to $fails. A gate that stops without
# a FAIL line (compile error, panic) counts as one failure.
run_go_gate() {
  gate_name="$1"
  shift
  gate_rc=0
  gate_out=$(cd "$DEFAULT_ROOT" && go run ./scripts "$@" 2>&1) || gate_rc=$?
  printf '%s\n' "$gate_out"
  gate_fails=$(printf '%s\n' "$gate_out" | grep -c '^FAIL ' || true)
  if [ "$gate_rc" -ne 0 ] && [ "$gate_fails" -eq 0 ]; then
    echo "FAIL [$gate_name] the gate stopped with exit code $gate_rc before it reported a result"
    gate_fails=1
  fi
  fails=$((fails + gate_fails))
}

run_audit() {
  root="$1"
  verify_bin="${VERIFY_BIN_OVERRIDE:-$root/target/release/karsi-verify}"
  fails=0
  warns=0

  # Check 1: relative source/config paths and {spec_dir}/ refs in examples/*/*.json must exist.
  c1_bad=0
  for cfg in "$root"/examples/*/*.json; do
    [ -f "$cfg" ] || continue
    cfg_dir=$(dirname -- "$cfg")
    # Extract quoted relative paths ending in .cu/.c/.py/.sh/.json (skip template placeholders and URLs).
    paths=$(grep -oE '"(\./|examples/|\{spec_dir\}/)[^"{}*[:space:]]+\.(cu|c|py|sh|json)"' "$cfg" | sed 's/^"//; s/"$//' | sort -u)
    for rel in $paths; do
      clean_rel="${rel#\{spec_dir\}/}"
      if [ ! -e "$cfg_dir/$clean_rel" ] && [ ! -e "$root/$clean_rel" ]; then
        echo "FAIL [C1 missing-example-ref] ${cfg#"$root"/}: $rel"
        c1_bad=$((c1_bad + 1))
      fi
    done
  done
  if [ "$c1_bad" -eq 0 ]; then
    echo "PASS [C1 example-refs]"
  else
    fails=$((fails + c1_bad))
  fi

  # Check 2: shipped candidate kernel sources must pass T0 karsi-verify lint kernel (IPC batch equivalent of --policy).
  c2_bad=0
  c2_checked=0
  if [ -x "$verify_bin" ]; then
    triton_policy="$root/examples/flashinfer_trace_adapter/lint-policy.triton.json"
    set --
    for cu in "$root"/examples/*/*.cu "$root"/examples/*/*.c; do
      [ -f "$cu" ] || continue
      base=$(basename -- "$cu")
      case "$base" in
        *harness*|*ref*|*bench*|*check*|*broken*) continue ;;
      esac
      set -- "$@" "default|$cu"
    done
    for py in "$root"/examples/flashinfer_trace_adapter/candidates/*.py; do
      [ -f "$py" ] || continue
      set -- "$@" "triton|$py"
    done
    c2_checked=$#
    if [ "$c2_checked" -gt 0 ]; then
      c2_res=$(awk '
        function esc(s) {
          gsub(/\\/, "\\\\", s); gsub(/"/, "\\\"", s); gsub(/\r/, "\\r", s); gsub(/\t/, "\\t", s)
          return s
        }
        BEGIN {
          pol_path = ARGV[1]; pol_json = ""
          while ((getline pl < pol_path) > 0) { pol_json = pol_json " " pl }
          close(pol_path)
          for (i = 2; i < ARGC; i++) {
            item = ARGV[i]; sep = index(item, "|")
            kind = substr(item, 1, sep - 1); p = substr(item, sep + 1)
            buf = ""; n = 0
            while ((getline line < p) > 0) {
              buf = (n == 0 ? esc(line) : buf "\\n" esc(line)); n++
            }
            close(p)
            if (n > 0) buf = buf "\\n"
            if (kind == "triton" && pol_json != "") {
              printf "{\"id\":%d,\"op\":\"lint_kernel\",\"payload\":{\"source\":\"%s\",\"policy\":%s}}\n", i - 1, buf, pol_json
            } else {
              printf "{\"id\":%d,\"op\":\"lint_kernel\",\"payload\":{\"source\":\"%s\"}}\n", i - 1, buf
            }
          }
          ARGC = 1
        }
      ' "$triton_policy" "$@" | "$verify_bin" ipc || true) # best-effort: a kernel without an answer fails below
      c2_idx=0
      for c2_item in "$@"; do
        c2_idx=$((c2_idx + 1))
        c2_path=${c2_item#*|}
        c2_line=$(printf '%s\n' "$c2_res" | sed -n "${c2_idx}p")
        if ! printf '%s\n' "$c2_line" | grep -qE '"passed"[[:space:]]*:[[:space:]]*true'; then
          echo "FAIL [C2 t0-lint] ${c2_path#"$root"/}: failed karsi-verify lint kernel"
          c2_bad=$((c2_bad + 1))
        fi
      done
    fi
    if [ "$c2_bad" -eq 0 ]; then
      echo "PASS [C2 t0-lint] ($c2_checked kernel file(s))"
    else
      fails=$((fails + c2_bad))
    fi
  else
    echo "WARN [C2 t0-lint] skipped ($verify_bin not built)"
    warns=$((warns + 1))
  fi

  # Check 3: core verification and optimization APIs must be defined and have >=1 non-test production caller.
  c3_bad=0
  c3_checked=0
  for sym in ZooAudit ParseNCU CheckHostGuard ReadProcessThreads NewEagleOptimizer NewEnsembleBandit CheckBottleneckAlignment LoadVerifierRules CheckVerifierRules RatchetEvict; do
    def_files=$(grep -rlE "func[[:space:]]+(\([^)]*\)[[:space:]]*)?${sym}[A-Za-z0-9_]*[[:space:]]*\(" "$root/internal" "$root/cmd" --include='*.go' --exclude='*_test.go' 2>/dev/null || true) # best-effort: an empty list fails below
    if [ -z "$def_files" ]; then
      echo "FAIL [C3 missing-core-api] $sym expected in internal/ or cmd/ Go code but no definition found"
      c3_bad=$((c3_bad + 1))
      continue
    fi
    c3_checked=$((c3_checked + 1))
    callers=$(grep -rnE "(^|[^A-Za-z0-9_])${sym}[A-Za-z0-9_]*[[:space:]]*\(" "$root/internal" "$root/cmd" --include='*.go' --exclude='*_test.go' 2>/dev/null | grep -vE ':[0-9]+:[[:space:]]*//' | grep -vE "func[[:space:]]+(\([^)]*\)[[:space:]]*)?${sym}[A-Za-z0-9_]*[[:space:]]*\(" || true) # best-effort: an empty list fails below
    if [ -z "$callers" ]; then
      echo "FAIL [C3 zero-prod-caller] $sym defined in Go code but has 0 non-test callers"
      c3_bad=$((c3_bad + 1))
    fi
  done
  if [ "$c3_checked" -eq 0 ]; then
    echo "PASS [C3 prod-callers] (0 target symbols defined)"
  elif [ "$c3_bad" -eq 0 ]; then
    echo "PASS [C3 prod-callers] ($c3_checked symbol(s) have prod callers)"
  else
    fails=$((fails + c3_bad))
  fi

  # Check 4: active specs/*.md (excluding archive/) consistency with go.mod & count warning.
  c4_bad=0
  first_dep=""
  if first_dep=$(has_go_mod_dep "$root/go.mod"); then
    :
  else
    first_dep=""
  fi
  active_count=0
  if [ -d "$root/specs" ]; then
    for sp in "$root"/specs/*.md; do
      [ -f "$sp" ] || continue
      active_count=$((active_count + 1))
      if [ -n "$first_dep" ]; then
        # Exclude ## 非目标 lines and 3rd table column (否决的方案) inside ## 关键决策.
        hit=$(awk '
          /^##[[:space:]]+/ {
            sec = $0
            sub(/^##[[:space:]]+([0-9]+[.、][[:space:]]*)?/, "", sec)
            next
          }
          sec ~ /^非目标/ { next }
          {
            line = $0
            if (sec ~ /^关键决策/ && line ~ /^[[:space:]]*\|/) {
              if (line ~ /^[[:space:]]*\|[[:space:]:|-]+\|[[:space:]]*$/) next
              n = split(line, cols, "|")
              if (n >= 4) line = cols[2] " | " cols[3]
            }
            if (line ~ /零外部依赖|零第三方[[:space:]]*Go[[:space:]]*依赖/) {
              print NR ": " line
            }
          }
        ' "$sp")
        if [ -n "$hit" ]; then
          echo "FAIL [C4 spec-gomod-conflict] ${sp#"$root"/}: claims zero external deps, but go.mod requires $first_dep"
          c4_bad=$((c4_bad + 1))
        fi
      fi
    done
  fi
  if [ "$active_count" -gt 2 ]; then
    echo "WARN [C4 active-specs] $active_count active specs in specs/ (>2); archive delivered specs and check parallel conflicts"
    warns=$((warns + 1))
  fi
  if [ "$c4_bad" -eq 0 ]; then
    echo "PASS [C4 spec-gomod-consistency]"
  else
    fails=$((fails + c4_bad))
  fi

  # Check 5: Architecture boundary lint (A1-A7) when scripts/arch_lint.sh is present.
  if [ -x "$root/scripts/arch_lint.sh" ]; then
    if "$root/scripts/arch_lint.sh" "$root"; then
      echo "PASS [C5 arch-lint]"
    else
      echo "FAIL [C5 arch-lint] scripts/arch_lint.sh failed"
      fails=$((fails + 1))
    fi
  fi

  # Check 6: Key OptimizeConfig fields must be consumed in internal/search outside optimize_config.go.
  c6_bad=0
  c6_checked=0
  opt_cfg="$root/internal/search/optimize_config.go"
  if [ -f "$opt_cfg" ]; then
    for fld in ProfilerBackend ObjectiveMode VerifierRulesDir SearchResidentT2 EnableDropout; do
      grep -qE "^[[:space:]]*${fld}[[:space:]]+" "$opt_cfg" || continue
      c6_checked=$((c6_checked + 1))
      hits=$(grep -rnE "(^|[^A-Za-z0-9_])${fld}([^A-Za-z0-9_]|$)" "$root/internal/search" --include='*.go' --exclude='*_test.go' --exclude='optimize_config.go' 2>/dev/null | grep -vE ':[0-9]+:[[:space:]]*//' || true) # best-effort: an empty list fails below
      if [ -z "$hits" ]; then
        echo "FAIL [C6 unread-optimize-config] $fld declared in optimize_config.go but never consumed in internal/search/"
        c6_bad=$((c6_bad + 1))
      fi
    done
    if [ "$c6_bad" -eq 0 ]; then
      echo "PASS [C6 optimize-config-consumed] ($c6_checked field(s))"
    else
      fails=$((fails + c6_bad))
    fi
  fi

  # Check 7: Go source files under cmd/ and internal/ must be gofmt-clean.
  if command -v gofmt >/dev/null 2>&1; then
    gf_targets=""
    [ -d "$root/cmd" ] && gf_targets="$gf_targets $root/cmd"
    [ -d "$root/internal" ] && gf_targets="$gf_targets $root/internal"
    if [ -n "$gf_targets" ]; then
      # shellcheck disable=SC2086
      if ! unfmt=$(gofmt -l $gf_targets 2>&1); then
        echo "FAIL [C7 gofmt] gofmt could not read every file: $unfmt"
        fails=$((fails + 1))
      elif [ -n "$unfmt" ]; then
        for uf in $unfmt; do
          echo "FAIL [C7 gofmt] ${uf#"$root"/} is not gofmt-formatted"
          fails=$((fails + 1))
        done
      else
        echo "PASS [C7 gofmt]"
      fi
    fi
  fi

  # Checks 8-10, 12-17: Go AST/go-types boundary gates.
  if [ -f "$DEFAULT_ROOT/scripts/ast_boundary_check.go" ] && command -v go >/dev/null 2>&1; then
    run_go_gate "ast-check" --root "$root"
    # Check 20: defect ledger and defect-class checks. The selftest fixtures of C1-C19 have no ledger;
    # C20 has its own selftest. This repository must have one.
    if [ -f "$root/docs/defect-classes.json" ] || [ "$root" = "$DEFAULT_ROOT" ]; then
      run_go_gate "C20 defect-classes" --root "$root" --classes
    fi
  else
    echo "FAIL [ast-check] go is not installed, so C8-C10 and C12-C20 did not run"
    fails=$((fails + 1))
  fi

  # Check 21b: Git-tracked .karsi runtime isolation (repository checkouts must have zero tracked files under .karsi/).
  if [ -e "$root/.git" ] && command -v git >/dev/null 2>&1; then
    if ! tracked_karsi=$(git -C "$root" ls-files .karsi 2>&1); then
      echo "FAIL [C21 storage-topology-closure] git could not list the tracked files: $tracked_karsi"
      fails=$((fails + 1))
    elif [ -n "$tracked_karsi" ]; then
      echo "FAIL [C21 storage-topology-closure] .karsi/ contains git-tracked files (must be 100% untracked runtime state): $tracked_karsi"
      fails=$((fails + 1))
    fi
  fi

  # Check 11: Anti-regression contract against known historical integration bugs (EXACT_SHAPE_ROUTE,
  # 2D-grid SKILL.md drift, hardcoded 2-line toy BaseTree stub, and filename-haystack evaluation).
  c11_bad=0
  for py_router_rel in "internal/synth/python_router.go" "internal/synth/python_render.go" "internal/search/python_router_synth.go"; do
    if [ -f "$root/$py_router_rel" ]; then
      if grep -vE '^[[:space:]]*//' "$root/$py_router_rel" | grep -qF "EXACT_SHAPE_ROUTE"; then
        echo "FAIL [C11 anti-regression-contract] $py_router_rel re-introduced EXACT_SHAPE_ROUTE shape table lookup; use monotonic O(1) physical numel/dim0/align predicates"
        c11_bad=$((c11_bad + 1))
      fi
    fi
  done
  if [ -f "$root/skills/kernel-agent-rsi/SKILL.md" ]; then
    if grep -qF "prefer loop-free 2D aligned static grids" "$root/skills/kernel-agent-rsi/SKILL.md"; then
      echo "FAIL [C11 anti-regression-contract] skills/kernel-agent-rsi/SKILL.md re-introduced 2D static grid prose conflicting with kb/triton-rocm-rdna3-tuning.md; recommend 1D single-row tiles"
      c11_bad=$((c11_bad + 1))
    fi
  fi
  for tf in "$root"/cmd/*/*.go "$root/internal/harness/flywheel.go"; do
    [ -f "$tf" ] || continue
    case "$tf" in *_test.go) continue ;; esac
    if grep -vE '^[[:space:]]*//' "$tf" | grep -qF "Optimize GPU kernel with strict oracle checks."; then
      echo "FAIL [C11 anti-regression-contract] ${tf#"$root"/} re-introduced hardcoded 2-line toy BaseTree stub; synthesize evaluation tasks from SQLite via harness.RunHarnessRSI"
      c11_bad=$((c11_bad + 1))
    fi
  done
  if [ -f "$root/internal/harness/rsi_loop.go" ]; then
    if grep -vE '^[[:space:]]*//' "$root/internal/harness/rsi_loop.go" | grep -qF "all.WriteString(k)"; then
      echo "FAIL [C11 anti-regression-contract] internal/harness/rsi_loop.go defaultEvaluateArm concatenates filename keys into evaluation haystack; evaluate file contents tree[k] only"
      c11_bad=$((c11_bad + 1))
    fi
    if grep -vE '^[[:space:]]*//' "$root/internal/harness/rsi_loop.go" | grep -qE '\b(RequiredTokens|ForbiddenTokens)\b'; then
      echo "FAIL [C11 anti-regression-contract] internal/harness/rsi_loop.go re-introduced substring self-grading fields (RequiredTokens/ForbiddenTokens); use real kernel corpus or EvaluateArmMetrics"
      c11_bad=$((c11_bad + 1))
    fi
  fi
  if [ "$c11_bad" -eq 0 ]; then
    echo "PASS [C11 anti-regression-contract]"
  else
    fails=$((fails + c11_bad))
  fi

  # Check 18: Layered retro & KB card lint (C18a kb/ KL01-KL08, C18b SKILL.md size & arch bleed, C18c DefaultEnforcers fixtures).
  c18_bad=0
  c18_cards=0
  if [ -d "$root/kb" ]; then
    if [ -x "$verify_bin" ]; then
      set --
      for kb_dir in "$root/kb" "$root/kb/curated"; do
        [ -d "$kb_dir" ] || continue
        for card in "$kb_dir"/*.json "$kb_dir"/*.md; do
          [ -f "$card" ] || continue
          cbase=$(basename -- "$card")
          case "$cbase" in
            NOTICE.md|index.json) continue ;;
          esac
          set -- "$@" "$card"
        done
      done
      c18_cards=$#
      if [ "$c18_cards" -gt 0 ]; then
        c18_res=$(awk '
          function esc(s) {
            gsub(/\\/, "\\\\", s); gsub(/"/, "\\\"", s); gsub(/\r/, "\\r", s); gsub(/\t/, "\\t", s)
            return s
          }
          BEGIN {
            for (i = 1; i < ARGC; i++) {
              p = ARGV[i]; buf = ""; n = 0
              while ((getline line < p) > 0) {
                buf = (n == 0 ? esc(line) : buf "\\n" esc(line)); n++
              }
              close(p)
              if (n > 0) buf = buf "\\n"
              printf "{\"id\":%d,\"op\":\"lint_kb\",\"payload\":{\"content\":\"%s\",\"config\":{}}}\n", i, buf
            }
            ARGC = 1
          }
        ' "$@" | "$verify_bin" ipc || true) # best-effort: a card without an answer fails below
        c18_idx=0
        for c18_card in "$@"; do
          c18_idx=$((c18_idx + 1))
          c18_line=$(printf '%s\n' "$c18_res" | sed -n "${c18_idx}p")
          if ! printf '%s\n' "$c18_line" | grep -qE '"passed"[[:space:]]*:[[:space:]]*true'; then
            echo "FAIL [C18 kb-card-lint] ${c18_card#"$root"/}: failed karsi-verify lint kb"
            c18_bad=$((c18_bad + 1))
          fi
        done
      fi
    else
      echo "WARN [C18 kb-card-lint] skipped ($verify_bin not built)"
      warns=$((warns + 1))
    fi
  fi
  if [ -f "$root/skills/kernel-agent-rsi/SKILL.md" ]; then
    sk_bytes=$(wc -c < "$root/skills/kernel-agent-rsi/SKILL.md" | tr -d ' ')
    if [ "$sk_bytes" -gt 6144 ]; then
      echo "FAIL [C18 skill-kb-layer-bleed] skills/kernel-agent-rsi/SKILL.md is ${sk_bytes} bytes (> 6144); move arch details to kb/"
      c18_bad=$((c18_bad + 1))
    fi
    if grep -qE '\b(gfx1100|gfx942|xcore1500|xcore1000|sm_80|sm_89|sm_90|sm_100|v_exp_f32|v_cos_f32|v_sin_f32)\b|__builtin_mxc_|>54 MiB' "$root/skills/kernel-agent-rsi/SKILL.md"; then
      echo "FAIL [C18 skill-kb-layer-bleed] skills/kernel-agent-rsi/SKILL.md leaks arch/ISA specifics; move them into kb/"
      c18_bad=$((c18_bad + 1))
    fi
  fi
  if [ -f "$root/internal/rsi/enforcers.go" ]; then
    enf_missing=$(awk '
      /func DefaultEnforcers\(\)/ { in_fn = 1; next }
      in_fn && /^\}/ { in_fn = 0; next }
      in_fn && /Tier:[[:space:]]*Tier(Guard|Lint|Gate)/ {
        if ($0 !~ /RegressionFixture:/) {
          print NR ": " $0
        }
      }
    ' "$root/internal/rsi/enforcers.go")
    if [ -n "$enf_missing" ]; then
      echo "FAIL [C18 missing-enforcer-fixture] internal/rsi/enforcers.go has non-prose rule(s) missing RegressionFixture"
      c18_bad=$((c18_bad + 1))
    fi
  fi
  if [ "$c18_bad" -eq 0 ]; then
    echo "PASS [C18 layered-retro-and-kb-lint] ($c18_cards card(s))"
  else
    fails=$((fails + c18_bad))
  fi

  echo "SUMMARY: fails=$fails warns=$warns"
  [ "$fails" -eq 0 ]
}

run_selftest() {
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/karsi-rba-XXXXXX")
  trap 'rm -rf "$tmp"' EXIT INT TERM

  # Use the real built karsi-verify if present so C2 tests the real linter against real KP09.
  if [ -x "$DEFAULT_ROOT/target/release/karsi-verify" ]; then
    VERIFY_BIN_OVERRIDE="$DEFAULT_ROOT/target/release/karsi-verify"
  fi

  bad_root="$tmp/bad"
  mkdir -p "$bad_root/examples/flash_mla_playbook" \
           "$bad_root/examples/cuda_adapter" \
           "$bad_root/examples/maca_adapter" \
           "$bad_root/internal/verify" \
           "$bad_root/internal/adapter" \
           "$bad_root/internal/evo" \
           "$bad_root/internal/search" \
           "$bad_root/internal/harness" \
           "$bad_root/internal/store" \
           "$bad_root/internal/campaign" \
           "$bad_root/internal/mcp" \
           "$bad_root/internal/tools" \
           "$bad_root/skills/kernel-agent-rsi" \
           "$bad_root/cmd/karsi-rsi" \
           "$bad_root/cmd/app" \
           "$bad_root/specs/archive"

  # Bad C1: missing ./parent_mla.cu + missing {spec_dir}/missing_adapter.py
  printf '{\n  "control_path": "./parent_mla.cu",\n  "compile_cmd": ["python3", "{spec_dir}/missing_adapter.py"]\n}\n' > "$bad_root/examples/flash_mla_playbook/optimize-config.slow-llm.json"
  # Bad C2: parent_kernel.cu using fopen( (tonight's real KP09 issue)
  printf '#include <stdio.h>\n__global__ void k() {}\nint helper() { FILE *f = fopen("ref.bin", "rb"); return f != 0; }\n' > "$bad_root/examples/cuda_adapter/parent_kernel.cu"
  # Bad C2 (expanded): non-cuda_* example using fopen( (KP09)
  printf '#include <stdio.h>\n__global__ void mla() {}\nint bad_io() { FILE *f = fopen("kv.bin", "rb"); return f != 0; }\n' > "$bad_root/examples/maca_adapter/parent_mla.cu"
  # Bad C3: ZooAudit defined (in zoo.go below), called only in *_test.go (tonight's real issue)
  printf 'package verify\nfunc TestZoo() { var c Client; c.ZooAudit() }\n' > "$bad_root/internal/verify/client_test.go"
  # Bad C3 (expanded): CheckHostGuard defined, called only in *_test.go
  printf 'package adapter\nfunc CheckHostGuard() {}\n' > "$bad_root/internal/adapter/host_guard.go"
  printf 'package adapter\nfunc TestHG() { CheckHostGuard() }\n' > "$bad_root/internal/adapter/host_guard_test.go"
  # Bad C3 (2026-12-23 audit): unwired optimizer/bandit/alignment/rules APIs
  printf 'package evo\nfunc NewEagleOptimizer() {}\nfunc NewEnsembleBandit() {}\n' > "$bad_root/internal/evo/eagle.go"
  printf 'package search\nfunc CheckBottleneckAlignment() {}\n' > "$bad_root/internal/search/antitrivial.go"
  printf 'package harness\nfunc LoadVerifierRules() {}\nfunc CheckVerifierRules() {}\n' > "$bad_root/internal/harness/rule_miner.go"
  # Bad C6 (2026-12-23 audit): ProfilerBackend declared in OptimizeConfig but never read
  printf 'package search\ntype OptimizeConfig struct {\n\tProfilerBackend string\n}\n' > "$bad_root/internal/search/optimize_config.go"
  # Bad C4: go.mod requires modernc.org/sqlite while spec claims 零外部依赖
  printf 'module demo\n\ngo 1.26.0\n\nrequire (\n\tmodernc.org/sqlite v1.64.0\n)\n' > "$bad_root/go.mod"
  printf '# Demo\n\n## 约束\n- 保持零外部依赖。\n' > "$bad_root/specs/2026-12-22-a.md"
  printf '# B\n' > "$bad_root/specs/2026-12-22-b.md"
  printf '# C\n' > "$bad_root/specs/2026-12-22-c.md"
  # Bad C7 (2026-12-29 audit): gofmt stops at a syntax error, and the gate took the empty list for a clean one
  mkdir -p "$bad_root/internal/broken"
  printf 'package broken\nfunc (\n' > "$bad_root/internal/broken/b.go"
  # Bad C8 (2026-12-24 audit): dead TPU hypotheses table (0 writers, 0 readers) + write-only reviews table (0 readers)
  printf 'CREATE TABLE hypotheses (id INTEGER PRIMARY KEY) STRICT;\nCREATE TABLE reviews (id INTEGER PRIMARY KEY) STRICT;\n' > "$bad_root/internal/store/schema.sql"
  printf 'package store\nfunc saveReview() string { return "INSERT INTO reviews (id) VALUES (1)" }\n' > "$bad_root/internal/store/db.go"
  mkdir -p "$bad_root/internal/datarsi"
  printf 'package datarsi\nconst badDDL = "CREATE TABLE rogue_tbl (id INT)"\n' > "$bad_root/internal/datarsi/schema.go"
  # Bad C9 (2026-12-24/26 audit): exported RunOptimizationDropout, dead const, and dead cmd/ unexported func
  printf 'package campaign\nconst DeadLegacyConst = 1\nfunc RunOptimizationDropout() {}\n' > "$bad_root/internal/campaign/sol.go"
  printf 'package main\nfunc unusedCmdHelper() {}\ntype genericBox[T any] struct{ unreadField T }\nfunc (b *genericBox[T]) unusedGenericMethod() {}\nvar _ genericBox[int]\n' > "$bad_root/cmd/app/dead.go"
  # Bad C10 (2026-12-24/26 audit): campaign_hints suggests recall(...) while focusedTools omits "recall"; tool_measure suggests removed quick_eval
  printf 'package mcp\nvar focusedTools = []string{"kb_search", "hw_get"}\n' > "$bad_root/internal/mcp/server.go"
  printf 'package tools\ntype ToolDef struct{ Name string }\nvar _ = ToolDef{Name: "recall"}\n' > "$bad_root/internal/tools/builtin.go"
  printf 'package search\nconst badHint = "query memory: recall(query=\\"tile\\", limit=3)"\n' > "$bad_root/internal/search/campaign_hints.go"
  printf 'package search\nconst badOldTool = "run quick_eval without cases"\n' > "$bad_root/internal/search/tool_measure.go"
  # Bad C16 (2026-12-26 audit): shadowed builtin tool + MCP handler arg missing from inputSchema
  printf 'func toolDefs(){}\nfunc (s *Server) callTool(name string) map[string]any {\n\tswitch name {\n\tcase "screen":\n\t\treturn s.toolScreen()\n\t}\n\treturn nil\n}\n' >> "$bad_root/internal/mcp/server.go"
  printf 'package mcp\nfunc defs() []map[string]any {\n\treturn []map[string]any{{"name": "screen", "inputSchema": map[string]any{"type": "object", "properties": map[string]any{"cases": map[string]any{"type": "array"}}}}} \n}\n' > "$bad_root/internal/mcp/tool_defs.go"
  # shellcheck disable=SC2016 # the fixture is Go or Rust source text
  printf 'package mcp\nfunc (s *Server) toolScreen() map[string]any {\n\tvar args struct { EarlyStopLambda float64 `json:"early_stop_lambda"` }\n\t_ = args\n\treturn nil\n}\n' > "$bad_root/internal/mcp/handlers_workflow.go"
  printf 'var _ = ToolDef{Name: "shadowed_tool"}\n' >> "$bad_root/internal/tools/builtin.go"
  # Bad C16 (2026-12-31 arch audit): a CLI command runs its own copy of a registered tool and only reports its use
  printf 'package main\nfunc cmdRecall() { observeCLIRead("recall", nil) }\nfunc observeCLIRead(tool string, res any) {}\n' > "$bad_root/cmd/app/cli_recall.go"
  # Bad C17 (2026-12-26 audit): Rust ipc.rs orphan opcode + ArchSpec field mismatch
  mkdir -p "$bad_root/crates/karsi-core/src"
  printf 'fn dispatch(op: &str) { match op {\n    "calibrate_stopper" => {},\n    _ => {}\n}}\n' > "$bad_root/crates/karsi-core/src/ipc.rs"
  printf 'pub struct ArchSpec {\n    pub name: Option<String>,\n}\n' > "$bad_root/crates/karsi-core/src/profiler.rs"
  printf 'pub struct TaskGraphSpec {\n    pub workers: usize,\n    pub inter_worker_handoff_us: f64,\n}\n' > "$bad_root/crates/karsi-core/src/megakernel.rs"
  # shellcheck disable=SC2016 # the fixture is Go or Rust source text
  printf 'package verify\ntype ArchSpec struct {\n\tName string `json:"name,omitempty"`\n\tL2CacheBytes uint64 `json:"l2_cache_bytes,omitempty"`\n}\ntype TaskGraphSpec struct {\n\tWorkers int `json:"workers"`\n}\n' > "$bad_root/internal/verify/client.go"
  printf 'package verify\nfunc (c *Client) ZooAudit() {}\n' > "$bad_root/internal/verify/zoo.go"
  # Bad C11 (2026-12-24 audit): EXACT_SHAPE_ROUTE lookup table, 2D static grid SKILL.md drift, and toy BaseTree stub
  printf 'package search\nconst pyRouter = "EXACT_SHAPE_ROUTE = {}"\n' > "$bad_root/internal/search/python_router_synth.go"
  printf '# Skill\n- prefer loop-free 2D aligned static grids for elementwise ops\n' > "$bad_root/skills/kernel-agent-rsi/SKILL.md"
  printf 'package main\nconst toyBrief = "Optimize GPU kernel with strict oracle checks."\n' > "$bad_root/cmd/karsi-rsi/main.go"
  # Bad C12 (2026-12-25 audit): (a) DefaultKernelSurfaceSpec declares brief.md while cmd_campaign_run.go hardcodes prompt,
  # (b) sidecar cmd_rsi.go calls CurateOnline while primary CampaignService in internal/search never reaches it,
  # (c) RecallForMode reads "global" while CurateOnline writes only campaign scope, and
  # (d) synthesizeEvalTasksFromDB grades by tautological "# Slow->Fast Lessons" markdown header.
  mkdir -p "$bad_root/internal/datarsi" "$bad_root/cmd/kernel-agent-rsi"
  printf 'package harness\ntype SurfaceSpec struct{ AlwaysOn []string; HooksFile string }\nfunc DefaultKernelSurfaceSpec() SurfaceSpec { return SurfaceSpec{AlwaysOn: []string{"brief.md"}, HooksFile: "hooks.json"} }\n' > "$bad_root/internal/harness/surface.go"
  printf 'package harness\ntype HintPolicy struct{ UnusedPolicyKnob int }\n' > "$bad_root/internal/harness/live_surface.go"
  printf 'package main\nfunc hardcodedPrompt() string { return "Optimize the kernel hardcoded" }\n' > "$bad_root/cmd/kernel-agent-rsi/cmd_campaign_run.go"
  printf 'package search\ntype CampaignService struct{}\nfunc (s *CampaignService) Start() {}\nfunc deadHelperNeverCalledByCampaignService() { CurateOnline() }\nfunc CurateOnline() {}\n' > "$bad_root/internal/search/campaign_service.go"
  printf 'package search\nfunc RecallForMode() string { return "global" }\n' > "$bad_root/internal/search/long_horizon.go"
  printf 'package datarsi\nfunc CurateOnline() string { return "campaign-only" }\n' > "$bad_root/internal/datarsi/online_curate.go"
  printf 'package harness\nfunc synthesizeEvalTasksFromDB() []string { return []string{"# Slow->Fast Lessons"} }\n' > "$bad_root/internal/harness/rsi_loop.go"
  # Bad C13-C15 (2026-12-25 auditability closure): write-only ratchet_pool.json, dead gain_pct schema in eligibleForGateRetest, and silent _ = IngestCampaignLedger
  cat > "$bad_root/internal/search/campaign_rsi_bridge.go" <<'EOF_BAD_BRIDGE'
package search

import "os"

func updateRatchetPool() {
	_ = os.WriteFile("ratchet_pool.json", []byte("[]"), 0o644)
	_ = os.WriteFile("diag_ir_events.jsonl", []byte("{}\n"), 0o644)
}

func eligibleForGateRetest() bool {
	var res struct {
		GainPct float64 `json:"gain_pct"`
	}
	return res.GainPct > 0
}

func runCloseEpochRSI() {
	_, _ = IngestCampaignLedger()
}
EOF_BAD_BRIDGE

  # Bad C19 (2026-12-27 chain review): raw blob typo "control_src", silent _ = ApplyPlaybookDeltas in datarsi,
  # and PythonRouterResult{Source: ...} missing ExpectedGeomean.
  mkdir -p "$bad_root/internal/memory"
  printf 'package memory\nfunc brokenBlob() string { return "control_src" }\n' > "$bad_root/internal/memory/coverage.go"
  printf 'package datarsi\nfunc silentDrop() { _ = ApplyPlaybookDeltas() }\nfunc ApplyPlaybookDeltas() error { return nil }\n' > "$bad_root/internal/datarsi/distill.go"
  printf 'package search\ntype PythonRouterResult struct { Source string; ExpectedGeomean float64 }\nfunc nativeBroken(s string) PythonRouterResult { return PythonRouterResult{Source: s} }\n' > "$bad_root/internal/search/native_router_synth.go"

  # Bad C18 (2026-12-26 layered retro & KB lint): dirty KB card, arch-leaking SKILL.md, missing RegressionFixture
  mkdir -p "$bad_root/kb" "$bad_root/internal/rsi"
  printf '{"wiki_id":"bad.generic","type":"technique-card","status":"validated","applies_to":{"arch":["generic"]},"index_summary":"Bad card"}\n' > "$bad_root/kb/bad_card.json"
  printf '# Skill\n- use gfx1100 v_exp_f32 here\n' >> "$bad_root/skills/kernel-agent-rsi/SKILL.md"
  printf 'package rsi\nfunc DefaultEnforcers() []EnforcerEntry {\n\treturn []EnforcerEntry{{RuleID: "r1", Title: "t", Tier: TierLint, Enforcer: "x"}}\n}\n' > "$bad_root/internal/rsi/enforcers.go"

  # Bad C21 (2026-12-29 storage topology closure): !.karsi/memory/ gitignore exception and ad-hoc filepath.Join(..., "enforcers.json")
  printf '!.karsi/memory/\n' > "$bad_root/.gitignore"
  printf 'package main\nimport "path/filepath"\nfunc bypassC21(d string) string { return filepath.Join(d, "enforcers.json") }\nvar scanRootsC21 = []string{".karsi", "docs"}\n' > "$bad_root/cmd/app/bad_paths.go"

  bad_out=$(run_audit "$bad_root" 2>&1 || true) # best-effort: this fixture must fail, and the markers below say how
  st_fail=0
  for marker in "FAIL [C1 missing-example-ref] examples/flash_mla_playbook/optimize-config.slow-llm.json: ./parent_mla.cu" "FAIL [C1 missing-example-ref] examples/flash_mla_playbook/optimize-config.slow-llm.json: {spec_dir}/missing_adapter.py" "FAIL [C3 zero-prod-caller] ZooAudit" "FAIL [C3 zero-prod-caller] CheckHostGuard" "FAIL [C3 zero-prod-caller] NewEagleOptimizer" "FAIL [C3 zero-prod-caller] NewEnsembleBandit" "FAIL [C3 zero-prod-caller] CheckBottleneckAlignment" "FAIL [C3 zero-prod-caller] LoadVerifierRules" "FAIL [C3 zero-prod-caller] CheckVerifierRules" "FAIL [C6 unread-optimize-config] ProfilerBackend" "FAIL [C7 gofmt] gofmt could not read every file" "FAIL [C4 spec-gomod-conflict]" "WARN [C4 active-specs]" "FAIL [C8 sqlite-table-rw-closure] table hypotheses" "FAIL [C8 sqlite-table-rw-closure] table reviews" "FAIL [C8 sqlite-single-ddl-home] internal/datarsi/schema.go:2" "FAIL [C9 zero-orphan-exports] internal/campaign/sol.go:3 RunOptimizationDropout" "FAIL [C9 dead-symbol] internal/campaign/sol.go:2 DeadLegacyConst" "FAIL [C9 zero-orphan-exports] cmd/app/dead.go:2 unusedCmdHelper" "FAIL [C9 dead-symbol] cmd/app/dead.go:3 genericBox.unreadField" "FAIL [C9 zero-orphan-exports] cmd/app/dead.go:4 *genericBox[T].unusedGenericMethod" "FAIL [C10 mcp-hint-tool-reachability] internal/search/campaign_hints.go" "FAIL [C10 mcp-hint-tool-reachability] internal/search/tool_measure.go" "FAIL [C11 anti-regression-contract] internal/search/python_router_synth.go" "FAIL [C11 anti-regression-contract] skills/kernel-agent-rsi/SKILL.md" "FAIL [C11 anti-regression-contract] cmd/karsi-rsi/main.go" "FAIL [C12 primary-entrypoint-closure] cmd/kernel-agent-rsi/cmd_campaign_run.go" "FAIL [C12 primary-entrypoint-closure] surface file \"brief.md\"" "FAIL [C12 primary-entrypoint-closure] CurateOnline is unreachable from (*CampaignService) exported methods" "FAIL [C12 primary-entrypoint-closure] HintPolicy.UnusedPolicyKnob" "FAIL [C12 primary-entrypoint-closure] partition skew" "FAIL [C12 primary-entrypoint-closure] internal/harness/rsi_loop.go synthesizeEvalTasksFromDB uses tautological markdown header" "FAIL [C13 persistent-json-rw-closure] \"ratchet_pool.json\"" "FAIL [C13 persistent-json-rw-closure] \"diag_ir_events.jsonl\"" "FAIL [C14 json-contract-fidelity]" "FAIL [C15 no-silent-rsi-error-drop]" "FAIL [C15 no-silent-rsi-error-drop] internal/datarsi/distill.go" "FAIL [C16 mcp-builtin-schema-parity] tool \"shadowed_tool\"" "FAIL [C16 mcp-builtin-schema-parity] handlers_workflow.go.toolScreen decodes arg \"early_stop_lambda\"" "FAIL [C16 mcp-builtin-schema-parity] cmd/ reports use of tool \"recall\"" "FAIL [C17 go-rust-ipc-archspec-parity] Rust ipc.rs exposes IPC op \"calibrate_stopper\"" "FAIL [C17 go-rust-ipc-archspec-parity] Go ArchSpec field \"l2_cache_bytes\"" "FAIL [C17 go-rust-ipc-archspec-parity] Rust TaskGraphSpec field \"inter_worker_handoff_us\"" "FAIL [C18 skill-kb-layer-bleed]" "FAIL [C18 missing-enforcer-fixture]" "FAIL [C19 memory-blob-and-router-closure] internal/memory/coverage.go" "FAIL [C19 memory-blob-and-router-closure] internal/search/native_router_synth.go" "FAIL [C21 storage-topology-closure] .gitignore:1" "FAIL [C21 storage-topology-closure] cmd/app/bad_paths.go:3" "FAIL [C21 storage-topology-closure] cmd/app/bad_paths.go:4"; do
    if ! printf '%s\n' "$bad_out" | grep -qF "$marker"; then
      echo "SELFTEST FAIL: expected '$marker'"
      echo "$bad_out"
      st_fail=1
    fi
  done
  if [ -n "$VERIFY_BIN_OVERRIDE" ]; then
    for m in "FAIL [C2 t0-lint] examples/cuda_adapter/parent_kernel.cu" "FAIL [C2 t0-lint] examples/maca_adapter/parent_mla.cu" "FAIL [C18 kb-card-lint] kb/bad_card.json"; do
      if ! printf '%s\n' "$bad_out" | grep -qF "$m"; then
        echo "SELFTEST FAIL: expected '$m'"
        echo "$bad_out"
        st_fail=1
      fi
    done
  fi

  # Good fixture: all checks C1-C11 must pass with 0 fails and 0 warns.
  good_root="$tmp/good"
  mkdir -p "$good_root/examples/flash_mla_playbook" \
           "$good_root/examples/cuda_adapter" \
           "$good_root/internal/verify" \
           "$good_root/internal/funnel" \
           "$good_root/internal/store" \
           "$good_root/internal/mcp" \
           "$good_root/internal/search" \
           "$good_root/cmd/app" \
           "$good_root/specs"

  printf '// clean kernel\n' > "$good_root/examples/flash_mla_playbook/parent_mla.cu"
  printf '{\n  "control_path": "./parent_mla.cu"\n}\n' > "$good_root/examples/flash_mla_playbook/optimize-config.slow-llm.json"
  printf '__global__ void vec_add(const float *a, float *b, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) b[i] = a[i]; }\n' > "$good_root/examples/cuda_adapter/parent_kernel.cu"
  printf 'CREATE TABLE campaigns (id TEXT PRIMARY KEY) STRICT;\n' > "$good_root/internal/store/schema.sql"
  printf 'package store\n\nfunc TouchCampaigns() (string, string) {\n\treturn "INSERT INTO campaigns (id) VALUES (?)", "SELECT id FROM campaigns"\n}\n' > "$good_root/internal/store/db.go"
  printf 'package verify\n\ntype Client struct{}\n\nfunc (c *Client) ZooAudit() {}\nfunc ParseNCU() {}\nfunc CheckHostGuard() {}\nfunc ReadProcessThreads() {}\nfunc NewEagleOptimizer() {}\nfunc NewEnsembleBandit() {}\nfunc CheckBottleneckAlignment() {}\nfunc LoadVerifierRules() {}\nfunc CheckVerifierRules() {}\nfunc RatchetEvict() {}\n' > "$good_root/internal/verify/client.go"
  printf 'package funnel\n\nimport (\n\t"demo/internal/store"\n\t"demo/internal/verify"\n)\n\nfunc Run(c *verify.Client) {\n\tc.ZooAudit()\n\tverify.ParseNCU()\n\tverify.CheckHostGuard()\n\tverify.ReadProcessThreads()\n\tverify.NewEagleOptimizer()\n\tverify.NewEnsembleBandit()\n\tverify.CheckBottleneckAlignment()\n\tverify.LoadVerifierRules()\n\tverify.CheckVerifierRules()\n\tverify.RatchetEvict()\n\t_, _ = store.TouchCampaigns()\n}\n' > "$good_root/internal/funnel/oracle.go"
  printf 'package mcp\n\nvar focusedTools = []string{"kb_search", "hw_get", "recall"}\n\nfunc FocusedCount() int { return len(focusedTools) }\n' > "$good_root/internal/mcp/server.go"
  printf 'package search\n\nfunc HintSample() string { return "query memory: recall(query=\\"tile\\", limit=3)" }\n' > "$good_root/internal/search/campaign_hints.go"
  printf 'package main\n\nimport (\n\t"demo/internal/funnel"\n\t"demo/internal/mcp"\n\t"demo/internal/search"\n)\n\nfunc main() {\n\tfunnel.Run(nil)\n\t_ = mcp.FocusedCount()\n\t_ = search.HintSample()\n}\n' > "$good_root/cmd/app/main.go"
  # A generic type that is used must pass C9: its uses name an instance, not the declaration.
  printf 'package main\n\ntype memo[T any] struct{ val T }\n\nfunc (m *memo[T]) get() T { return m.val }\n\nvar shared = memo[int]{val: 1}\n\nfunc init() { println(shared.get()) }\n' > "$good_root/cmd/app/generic.go"
  if command -v gofmt >/dev/null 2>&1; then
    gofmt -w "$good_root/internal" "$good_root/cmd"
  fi
  printf 'module demo\n\ngo 1.26.0\n\nrequire modernc.org/sqlite v1.64.0\n' > "$good_root/go.mod"
  printf '# Demo\n\n## 约束\n- 允许纯 Go modernc.org/sqlite。\n\n## 非目标\n- 零外部依赖。\n' > "$good_root/specs/2026-12-22-a.md"

  good_out=$(run_audit "$good_root" 2>&1) || {
    echo "SELFTEST FAIL: good fixture should exit 0"
    echo "$good_out"
    st_fail=1
  }
  if ! printf '%s\n' "$good_out" | grep -qF "SUMMARY: fails=0 warns=0"; then
    echo "SELFTEST FAIL: good fixture expected fails=0 warns=0"
    echo "$good_out"
    st_fail=1
  fi

  # C20 has Go fixtures. A gate that cannot start must also count as a failure.
  (cd "$DEFAULT_ROOT" && go run ./scripts --class-selftest) || st_fail=1
  fails=0
  run_go_gate "broken-gate" --no-such-flag > /dev/null
  if [ "$fails" -ne 1 ]; then
    echo "SELFTEST FAIL: a gate that cannot start was accepted"
    st_fail=1
  fi

  if [ "$st_fail" -eq 0 ]; then
    echo "selftest OK (all historical bad samples caught, good fixture clean)"
    return 0
  fi
  return 1
}

if [ "${1:-}" = "--selftest" ]; then
  run_selftest
  exit $?
fi

run_audit "${1:-$DEFAULT_ROOT}"
