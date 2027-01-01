#!/bin/sh
# sync_github_dataset.sh - Incremental harvest, double leak-check, and push to public GitHub dataset repo.
# Never stages .karsi/dataset/private/ and leaves zero extra clone directory on the local disk.
#
# Usage:
#   ./scripts/sync_github_dataset.sh [--repo err0r4eve3/karsi-dataset] [--dry-run] [--remove-runs FILE]
#
# --remove-runs names the public run IDs, one per line, that this sync may delete.

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
DATASET_REPO="err0r4eve3/karsi-dataset"
DRY_RUN=0
REMOVE_RUNS=/dev/null

while [ $# -gt 0 ]; do
  case "$1" in
    --repo)
      DATASET_REPO="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --remove-runs)
      REMOVE_RUNS="$2"
      [ -f "$REMOVE_RUNS" ] || { echo "no such file: $REMOVE_RUNS" >&2; exit 2; }
      shift 2
      ;;
    *)
      echo "usage: $0 [--repo owner/name] [--dry-run] [--remove-runs FILE]" >&2
      exit 2
      ;;
  esac
done

# A program that is older than the sources would write rows by old rules, and the checks below compare only the run IDs.
make -C "$REPO_ROOT" build > /dev/null
BIN="$REPO_ROOT/bin/kernel-agent-rsi"

# 1. Incremental harvest + integrity + benchmark build + built-in strict leak-check.
(cd "$REPO_ROOT" && "$BIN" rsi harvest --out docs/dataset-catalog.json --strict > /dev/null)

PUB_DIR="$REPO_ROOT/.karsi/dataset/public"
BENCH_DIR="$REPO_ROOT/.karsi/dataset/benchmarks"
CAT_DOC="$REPO_ROOT/docs/dataset-catalog.json"

for d in "$PUB_DIR" "$BENCH_DIR" "$CAT_DOC"; do
  if [ ! -e "$d" ]; then
    echo "missing required public artifact: $d" >&2
    exit 1
  fi
done

# 2. Prepare ephemeral shallow clone (auto-cleaned on exit so local disk stays lean).
TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/karsi-dataset-sync-XXXXXX")
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

if git ls-remote "https://github.com/${DATASET_REPO}.git" HEAD >/dev/null 2>&1 || gh repo view "$DATASET_REPO" >/dev/null 2>&1; then
  git clone --depth 1 "https://github.com/${DATASET_REPO}.git" "$TMP_DIR/repo"
else
  if [ "$DRY_RUN" -eq 1 ]; then
    mkdir -p "$TMP_DIR/repo"
    git -C "$TMP_DIR/repo" init -b main -q
  else
    gh repo create "$DATASET_REPO" --public --description "KARSI-Corpus & KARSI-Bench: Heterogeneous GPU Kernel Optimization Trajectories, Evaluator Calibration, and Multi-Shape Operator Benchmarks"
    mkdir -p "$TMP_DIR/repo"
    git -C "$TMP_DIR/repo" init -b main -q
    git -C "$TMP_DIR/repo" remote add origin "https://github.com/${DATASET_REPO}.git"
  fi
fi

STAGE="$TMP_DIR/repo"
rm -rf "$STAGE/public" "$STAGE/benchmarks"
mkdir -p "$STAGE/public" "$STAGE/benchmarks"

cp -R "$PUB_DIR/." "$STAGE/public/"
cp -R "$BENCH_DIR/." "$STAGE/benchmarks/"
cp "$CAT_DOC" "$STAGE/dataset-catalog.json"
if [ -f "$REPO_ROOT/LICENSE" ]; then
  cp "$REPO_ROOT/LICENSE" "$STAGE/LICENSE"
fi

cat > "$STAGE/README.md" <<'EOF'
# KARSI-Corpus & KARSI-Bench

Public experiment dataset and three-track benchmark suite from [kernel-agent-rsi](https://github.com/err0r4eve3/kernel-agent-rsi), covering heterogeneous GPU kernel optimization (`sm_80`, `sm_89`, `gfx1100`, `xcore1000`, `xcore1020`, `xcore1500`), evaluator anti-cheat and timing-bias calibration, and multi-turn attribution trajectories.

## Directory Layout

| Path | Schema | Content |
|---|---|---|
| `dataset-catalog.json` | `karsi-bench-suite/v1` | Global summary counts, architecture breakdown, and SHA-256 track checksums |
| `public/runs.jsonl` | `karsi-corpus/v1` | Deduplicated campaigns and standalone evaluation batches (`record_kind`, `origin_regime`, `completeness_tier`, hardware, speedup, budget). `invalid` gives the reason why a run is no evidence |
| `public/steps.jsonl` | `karsi-corpus/v1` | Per-submission candidate evaluations, verdicts, the line that says why a kernel failed (`failure`), register/spill counters, and `blob_rel_path` links |
| `public/measurements.jsonl` | `karsi-corpus/v1` | Low-level paired ABBA timings, cold/warm cache flush protocols, and DVFS rank-reversal measurements |
| `public/blobs/sha256/` | Content-addressed | Exact SHA-256-verified kernel sources (`.py`, `.cu`, `.hip`, `.c`) referenced by `steps.jsonl` |
| `benchmarks/BENCH_MANIFEST.json` | `karsi-bench-suite/v1` | Integrity manifest for the three benchmark tracks |
| `benchmarks/calib-bench/calib_cases.jsonl` | Track 1 (`Calib-Bench`) | Evaluator oracle anti-cheat incidents and paired timing rank-reversal calibration cases |
| `benchmarks/campaign-bench/tasks.jsonl` | Track 2 (`Campaign-Bench`) | Multi-shape operator tasks (`core8` and `full`) with directional byte-floor lower bounds and empirical confirmed speedups |
| `benchmarks/evol-corpus/evol_trajectories.jsonl` | Track 3 (`Evol-Corpus`) | Uncontaminated `autonomous_agent` + `T_full` trajectories (`rlvr_confirmed`, `failure_recovery`, `kb_holdout_eval`) |

## Verification & Incremental Sync

From a checkout of `kernel-agent-rsi`, after `make build`:

```sh
# Check a clone of this repository, then build the three tracks again from its tables
./bin/kernel-agent-rsi bench suite --file /path/to/karsi-dataset --out-dir /path/to/karsi-dataset/benchmarks
# Maintainers only: publish the new runs of the local ledgers
./scripts/sync_github_dataset.sh
```
EOF

# The commit is public too. The clone has no name and address of its own, and git would make them from the login and the
# host name of this machine.
for key in user.name user.email; do
  value=$(git -C "$REPO_ROOT" config "$key") || {
    echo "ABORT: set $key for $REPO_ROOT first, because the public commit shows it" >&2
    exit 1
  }
  git -C "$STAGE" config "$key" "$value"
done
git -C "$STAGE" var GIT_AUTHOR_IDENT > "$TMP_DIR/identity"
git -C "$STAGE" var GIT_COMMITTER_IDENT >> "$TMP_DIR/identity"

# 3. Final gate: native Rust leak-check + personal host/alias grep across the entire staged repository and the identity of
# its commit. The repository must also pass the check that its README gives to readers.
"$BIN" leak-check "$STAGE" > /dev/null
"$BIN" bench suite --file "$STAGE" --out-dir "$TMP_DIR/suite" > /dev/null
if grep -r -i -E '\b(nda-private|restricted-private|px-ts|px-wan|px-mxfae|artex|winhome|winschool|meowbox|fiberstate|ovhkelee|ocichuncheon|homeserver|error4ever|daniel)\b' "$STAGE/public" "$STAGE/benchmarks" "$STAGE/dataset-catalog.json" "$STAGE/README.md" "$TMP_DIR/identity" >/dev/null 2>&1; then
  echo "ABORT: personal host alias or explicit nda-private marker detected in the staged public repo or in the identity of its commit" >&2
  exit 1
fi

# A local dataset that is behind the public one would delete the runs that it does not hold.
run_ids() { grep -o '"run_id": *"[^"]*"' | tr -d ' ' | sort -u; }
if git -C "$STAGE" cat-file -e HEAD:public/runs.jsonl 2>/dev/null; then
  git -C "$STAGE" show HEAD:public/runs.jsonl | run_ids > "$TMP_DIR/public-runs"
  run_ids < "$STAGE/public/runs.jsonl" > "$TMP_DIR/local-runs"
  sed 's/.*/"run_id":"&"/' "$REMOVE_RUNS" | sort -u > "$TMP_DIR/removable-runs"
  LOST=$(comm -23 "$TMP_DIR/public-runs" "$TMP_DIR/local-runs" | comm -23 - "$TMP_DIR/removable-runs")
  if [ -n "$LOST" ]; then
    echo "ABORT: the local dataset lacks $(echo "$LOST" | wc -l | tr -d ' ') public run(s), so this sync would delete them:" >&2
    echo "$LOST" | head -n 10 >&2
    echo "Copy public/ and benchmarks/ of the public repo into .karsi/dataset first, then run this script again." >&2
    echo "The copy replaces the local tables. Runs that are not public yet come back only from ledgers that still lie in .karsi, scratch or docs." >&2
    exit 1
  fi
fi

git -C "$STAGE" add -A
if git -C "$STAGE" diff --cached --quiet; then
  echo "karsi-dataset is already up to date."
  exit 0
fi

if [ "$DRY_RUN" -eq 1 ]; then
  git -C "$STAGE" status -s | head -n 30
  echo "DRY_RUN complete (staged cleanly, 0 leaks)."
  exit 0
fi

STAMP=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
git -C "$STAGE" commit -m "data(corpus,bench): incremental dataset & 3-track benchmark sync ($STAMP)"
git -C "$STAGE" push -u origin main
echo "Synced public dataset & benchmarks to https://github.com/${DATASET_REPO}"
