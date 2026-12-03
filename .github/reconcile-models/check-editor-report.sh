#!/usr/bin/env bash
# Checks that the editor's report is the judge's report with nothing added:
# every change the editor reports is one the judge made, every change the
# judge made is applied or moved to needs_human, and the judge's needs_human
# and skipped rows are all still there. The editor never saw the pages, so a
# row it invents has no source behind it.
# Usage: check-editor-report.sh JUDGE_REPORT EDITOR_REPORT
set -euo pipefail

[[ $# -eq 2 ]] || { echo "usage: check-editor-report.sh JUDGE_REPORT EDITOR_REPORT" >&2; exit 2; }
jq -n -e --slurpfile j "$1" --slurpfile e "$2" '
  def key: {offering, field};
  ($j[0]) as $j | ($e[0]) as $e
  | ($e.changes | map(del(.rule)) - ($j.changes | map(del(.rule)))) as $added
  | ($j.changes | map(key) - ($e.changes | map(key)) - ($e.needs_human | map(key))) as $lost
  | ($j.needs_human | map(key) - ($e.needs_human | map(key))) as $dropped_human
  | ($j.skipped - $e.skipped) as $dropped_skips
  | if ($added + $lost + $dropped_human + $dropped_skips | length) == 0 then true
    else ("editor report differs from the judge report: added \($added | length), lost \($lost | length), dropped needs_human \($dropped_human | length), dropped skipped \($dropped_skips | length)\n" | halt_error(1))
    end
' >/dev/null
