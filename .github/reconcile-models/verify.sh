#!/usr/bin/env bash
# The reconcile agent's one check of its uncommitted change: the check job's
# list (pr-job.sh) on the host, with no sandbox. It regenerates and checks
# the snapshot, tests every package the changed providers can break, lints
# the new lines and checks license headers. Each step prints one line when it
# passes; the first that fails prints only its failure output, without task's
# echo lines or the Go toolchain's stack frames, and ends the check, so the
# agent's context stays short.
# Usage: task catalog:verify
set -uo pipefail

# shellcheck source=sandbox.sh
source "$(dirname "$0")/sandbox.sh"

# The changed provider packages, tracked or new, and the catalogue.
dirs="$({ git diff --name-only HEAD -- 'providers/'; git ls-files --others --exclude-standard -- 'providers/'; } |
  awk -F/ 'NF > 2 { print "./providers/" $2 }' | sort -u | tr '\n' ' ')"
affected="$(affected_packages $dirs ./catalog)"
lint_pkgs="$(for d in $dirs; do printf '%s/... ' "$d"; done)"

log="$(mktemp)"
trap 'rm -f "$log"' EXIT
step() {
  local name="$1" filter="$2"
  shift 2
  if "$@" >"$log" 2>&1; then
    echo "ok: $name"
    return
  fi
  echo "FAILED: $name"
  # Passing packages and noise out; at most 150 lines of what failed.
  grep -v -E "^task: |^"$'\t'"/.*/\.build/go[0-9.]+/|$filter" "$log" | tail -n 150
  exit 1
}

step "task catalog:snapshot" '^$' task catalog:snapshot
step "task catalog:check" '^$' task catalog:check
# shellcheck disable=SC2086
step "go test -short ($(wc -w <<<"$affected" | tr -d ' ') packages)" '^(ok |\?|=== |--- PASS|PASS$)|no test files' \
  go test -short -count=1 $affected
# With nothing uncommitted, --new would lint the last commit's changes instead.
if [[ -n "$(git status --porcelain -- providers/ catalog/facts_data.go)" ]]; then
  # shellcheck disable=SC2086
  step "golangci-lint --new" '^$' .build/.bin/golangci-lint run --fix --new --timeout 10m $lint_pkgs ./catalog/...
else
  echo "ok: golangci-lint --new (nothing changed)"
fi
step "task license:check" '^$' task license:check
