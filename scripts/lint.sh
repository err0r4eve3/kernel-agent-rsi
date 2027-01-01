#!/usr/bin/env bash
# General linters for the four languages of this repository. `make lint` and CI both call this script.
#
#   scripts/lint.sh [go|rust|shell|python ...]   run the named linters (default: all)
#   scripts/lint.sh --selftest [language ...]    prove that each linter fails on a bad sample
#   scripts/lint.sh rust --update-baseline       write the Rust ratchet baseline again after a fix
#
# Versions are pinned here only. A linter that is missing or that cannot be downloaded is a failure.
set -euo pipefail

STATICCHECK_VERSION=v0.8.2
SHELLCHECK_VERSION=v0.12.0
RUFF_VERSION=0.17.8
RUST_VERSION=1.94.1

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
tools_dir=${KARSI_LINT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/karsi-lint}

# Lints whose existing hits are listed in docs/clippy-baseline.txt. The deny list is in Cargo.toml.
RATCHET_LINTS=(indexing_slicing string_slice cast_possible_truncation cast_possible_wrap cast_sign_loss)

die() {
  echo "FAIL [lint] $*" >&2
  exit 1
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

# fetch_tool NAME VERSION URL SHA256 prints the path of the verified executable.
fetch_tool() {
  local name=$1 version=$2 url=$3 want=$4
  local dir="$tools_dir/$name-$version-${want:0:12}"
  if [ ! -x "$dir/$name" ]; then
    local tmp
    mkdir -p "$tools_dir"
    tmp=$(mktemp -d "$tools_dir/.fetch.XXXXXX")
    if ! curl -fsSL --retry 3 --max-time 120 -o "$tmp/archive" "$url"; then
      rm -rf "$tmp"
      die "cannot download $name $version from $url"
    fi
    local got
    got=$(sha256_of "$tmp/archive")
    if [ "$got" != "$want" ]; then
      rm -rf "$tmp"
      die "$name $version has sha256 $got, want $want"
    fi
    mkdir "$tmp/out"
    tar -xzf "$tmp/archive" -C "$tmp/out" --strip-components=1
    [ -x "$tmp/out/$name" ] || die "$name $version: no executable in the archive"
    # best-effort: another process can finish first. Its copy passed the same checksum.
    mv "$tmp/out" "$dir" 2>/dev/null || true
    rm -rf "$tmp"
  fi
  [ -x "$dir/$name" ] || die "$name $version is not installed in $dir"
  echo "$dir/$name"
}

platform() { echo "$(uname -s)-$(uname -m)"; }

shellcheck_bin() {
  local arch sum
  case "$(platform)" in
    Darwin-arm64) arch=darwin.aarch64 sum=c014f7e5f766d68c9ce6f2cd322f8c2b7e531dc7ad7f008b30ec76b6d606a307 ;;
    Darwin-x86_64) arch=darwin.x86_64 sum=5d7d970bb3b1f4bbc085bb832931732628969873df9e13678cd0204ab540fc65 ;;
    Linux-aarch64) arch=linux.aarch64 sum=67c620344c90f87fe229844d537bc45499c9e6bb93efeb136d0ccf05b6f51aed ;;
    Linux-x86_64) arch=linux.x86_64 sum=11b3672390576d2dc9d7172d52d51a90f917100b07e0f840a1a96bcc6bc9294e ;;
    *) die "no pinned shellcheck for $(platform)" ;;
  esac
  fetch_tool shellcheck "$SHELLCHECK_VERSION" \
    "https://github.com/koalaman/shellcheck/releases/download/$SHELLCHECK_VERSION/shellcheck-$SHELLCHECK_VERSION.$arch.tar.gz" "$sum"
}

ruff_bin() {
  local arch sum
  case "$(platform)" in
    Darwin-arm64) arch=aarch64-apple-darwin sum=4a03725c823daa642e533db3a50b8d76b11149626ec39b0bcc1ad4b356704f5b ;;
    Darwin-x86_64) arch=x86_64-apple-darwin sum=5e195932481573e33ff329a081bf115d0f6aa551d81375810e6a23dcdedf6fb4 ;;
    Linux-aarch64) arch=aarch64-unknown-linux-musl sum=4c2f3c40d424e66fb888fad9b4fdae1f08459f45ddd09bb5b517cbdeac41e2aa ;;
    Linux-x86_64) arch=x86_64-unknown-linux-musl sum=fdd7fac9ac7658db5c045c6683438e08e3f524f9bad68ed7e898b96e3915b96e ;;
    *) die "no pinned ruff for $(platform)" ;;
  esac
  fetch_tool ruff "$RUFF_VERSION" \
    "https://github.com/astral-sh/ruff/releases/download/$RUFF_VERSION/ruff-$arch.tar.gz" "$sum"
}

# Clippy finds different things in each release, so the ratchet needs one exact toolchain.
pinned_cargo() {
  if [ "$(cargo --version 2>/dev/null | cut -d' ' -f2)" = "$RUST_VERSION" ]; then
    cargo "$@"
  elif command -v rustup >/dev/null 2>&1 && rustup run "$RUST_VERSION" cargo clippy --version >/dev/null 2>&1; then
    rustup run "$RUST_VERSION" cargo "$@"
  else
    die "Rust $RUST_VERSION with clippy is missing; run: rustup toolchain install $RUST_VERSION --component clippy"
  fi
}

lint_go() { go run "honnef.co/go/tools/cmd/staticcheck@$STATICCHECK_VERSION" "${@:-./...}"; }

lint_shell() {
  local bin
  bin=$(shellcheck_bin)
  if [ $# -eq 0 ]; then
    local files=()
    while IFS= read -r f; do files+=("$f"); done < <(git ls-files --cached --others --exclude-standard -- '*.sh')
    [ "${#files[@]}" -gt 0 ] || die "found no shell scripts"
    set -- "${files[@]}"
  fi
  "$bin" "$@"
}

lint_python() {
  local bin
  bin=$(ruff_bin)
  "$bin" check --quiet --no-cache --config ruff.toml "${@:-.}"
}

lint_rust() {
  local flags=() l log mode=${1:-}
  for l in "${RATCHET_LINTS[@]}"; do flags+=(-W "clippy::$l"); done
  pinned_cargo clippy --quiet --workspace --all-targets -- -D warnings
  log=$(mktemp)
  if ! pinned_cargo clippy --quiet --workspace --lib --bins --message-format=json -- "${flags[@]}" >"$log"; then
    jq -r 'select(.reason == "compiler-message" and .message.level == "error") | .message.rendered' "$log" >&2
    rm -f "$log"
    die "clippy reported errors"
  fi
  local status=0
  go run ./scripts --clippy-ratchet "$log" ${mode:+--update-baseline} || status=$?
  rm -f "$log"
  return "$status"
}

# Each sample breaks one rule. The linter must reject it, and must accept the repository.
selftest() {
  local tmp lang bad=0
  tmp=$(mktemp -d)
  # shellcheck disable=SC2064 # expand now: tmp is local
  trap "rm -rf '$tmp'" EXIT
  for lang in "$@"; do
    case "$lang" in
      go)
        mkdir "$tmp/go"
        printf 'package main\n\nfunc main() {\n\ts := []int{1}\n\ts = append(s, 2)\n\tif len(s) < 0 {\n\t\tpanic(s)\n\t}\n}\n' >"$tmp/go/main.go"
        if lint_go "$tmp/go/main.go" >/dev/null 2>"$tmp/err"; then bad=1; echo "SELFTEST FAIL: go"; fi
        # A broken tool also exits with an error. It must be a finding.
        if [ -s "$tmp/err" ] && ! grep -q 'exit status 1' "$tmp/err"; then bad=1; cat "$tmp/err"; fi
        ;;
      shell)
        # shellcheck disable=SC2016 # the sample needs the literal text
        printf '#!/bin/sh\nrm -rf $1/*\n' >"$tmp/bad.sh"
        if lint_shell "$tmp/bad.sh" >"$tmp/out" || ! grep -q SC2086 "$tmp/out"; then bad=1; echo "SELFTEST FAIL: shell"; fi
        ;;
      python)
        printf 'def f():\n    return missing_name\n' >"$tmp/bad.py"
        if lint_python "$tmp/bad.py" >"$tmp/out" || ! grep -q F821 "$tmp/out"; then bad=1; echo "SELFTEST FAIL: python"; fi
        ;;
      rust)
        go run ./scripts --clippy-ratchet-selftest || bad=1
        ;;
    esac
  done
  [ "$bad" -eq 0 ] || return 1
  echo "lint selftest OK ($*)"
}

mode=run
update=
langs=()
for a in "$@"; do
  case "$a" in
    --selftest) mode=selftest ;;
    --update-baseline) update=1 ;;
    go | rust | shell | python) langs+=("$a") ;;
    *) die "unknown argument $a" ;;
  esac
done
[ "${#langs[@]}" -gt 0 ] || langs=(go rust shell python)

if [ "$mode" = selftest ]; then
  selftest "${langs[@]}"
  exit
fi
failed=0
for lang in "${langs[@]}"; do
  # A subshell keeps `die` inside one language, so that one run reports every language.
  set +e
  if [ "$lang" = rust ]; then (set -e; lint_rust "$update"); else (set -e; "lint_$lang"); fi
  status=$?
  set -e
  if [ "$status" -eq 0 ]; then echo "PASS [lint $lang]"; else echo "FAIL [lint $lang]"; failed=1; fi
done
exit "$failed"
