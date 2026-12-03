#!/usr/bin/env bash
# Writes the reconcile agent's inputs that need no model into .reconcile/:
# catalog.txt, the vendor's current catalogue values (catalog-view.jq), so the
# agent reads one short list instead of every models.go whole. Run from the
# checkout's root after any earlier vendor's commit is checked out.
# Usage: prepare-inputs.sh VENDOR
set -euo pipefail

vendor="${1:?usage: prepare-inputs.sh VENDOR}"
dir="$(dirname "$0")"
prefix="$(jq -er --arg v "$vendor" '.[$v].gate.model_prefix' "$dir/named-sources.json")"
mkdir -p .reconcile
jq -r --arg prefix "$prefix" -f "$dir/catalog-view.jq" catalog/snapshot.json >.reconcile/catalog.txt

# pack.md, the values the gate's pages don't confirm and the evidence for
# them (check-first.py), so the judge reads one short file instead of every
# page. Anthropic only for now; other vendors work from the pages.
if [[ "$vendor" == anthropic && -d .reconcile/gate/text ]]; then
  python3 -I "$dir/check-first.py" .reconcile/gate/text catalog/snapshot.json --pack .reconcile/pack.md >/dev/null
fi
