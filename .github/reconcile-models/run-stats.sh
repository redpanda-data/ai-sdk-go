#!/usr/bin/env bash
# Writes the agent run's stats to the job summary: numbers, fixed reasons and
# the names of denied programs only, never text the agent wrote, because this
# repository's run logs and summaries are public.
# Usage: run-stats.sh EXECUTION_FILE REPORT
set -euo pipefail

# EXECUTION_FILE may be empty: the action sets no path when Claude didn't run.
[[ $# -eq 2 ]] || { echo "usage: run-stats.sh EXECUTION_FILE REPORT" >&2; exit 2; }
execution="$1"
report="$2"
summary="${GITHUB_STEP_SUMMARY:-/dev/stdout}"

if [[ ! -s "$execution" ]]; then
  echo "### Agent run"$'\n\n'"No execution log: the agent step didn't finish." >>"$summary"
  exit 0
fi

# The execution log is a JSON array of messages, or one message per line;
# the last "result" message holds the totals and the permission denials.
stats="$(jq -n -r --arg ws "${GITHUB_WORKSPACE:-$PWD}" '
  def safe($re): if type == "string" and test($re) then . else "other" end;
  def num: if type == "number" then (. * 100 | round / 100 | tostring) else "?" end;
  def program:
    (split(" ") | map(select(length > 0) | gsub("[\"\u0027]"; ""))) as $words
    | ($words[0] // "" | sub(".*/"; "") | safe("^[a-z0-9._-]{1,24}$")) as $first
    | if ($first | IN("git", "go", "task", "gh")) then $first + " " + ($words[1] // "" | safe("^[a-z0-9:._-]{1,24}$"))
      elif $first == "curl" then "curl " + (first($words[] | capture("^https?://(?<h>[^/?#]+)").h) // "" | safe("^[a-z0-9.-]{1,60}$"))
      else $first end;
  # A file path relative to the checkout; one the agent passed relatively keeps a "./" so it stands out.
  def rel: if startswith($ws + "/") then .[($ws | length) + 1:] elif startswith("/") then . else "./" + . end;
  # A tool call named by its tool, for Bash by the programs it runs, and for
  # a denied file tool by its file.
  def call_name($tool; $command; $path):
    ($tool | safe("^[A-Za-z0-9_]{1,40}$")) as $t
    | if $t == "Bash" then
        "Bash: " + ([$command // "" | splits("\\s*(\\|\\||&&|\\||;|\\n)\\s*") | select(length > 0) | program][:6] | join(" + "))
      elif ($path | type) == "string" then $t + " " + ($path | rel | safe("^[A-Za-z0-9_./-]{1,160}$"))
      else $t end;
  def counts: group_by(.) | map({name: .[0], n: length}) | sort_by(-.n, .name) | map("`\(.name)` (×\(.n))") | join(", ");
  [inputs] | map(if type == "array" then .[] else . end)
  | (map(select(.type == "result")) | last) as $r
  | ($r.permission_denials // [] | map(call_name(.tool_name; .tool_input.command; .tool_input.file_path))) as $denied
  | ([.[] | select(.type == "assistant") | .message.content[]? | select(.type == "tool_use") | call_name(.name; .input.command; null)]) as $calls
  | [
      "| Result | Turns | Cost (USD) | Duration (s) | Denied tool calls |",
      "|---|---|---|---|---|",
      "| \($r.subtype | safe("^[a-z_]{1,30}$")) | \($r.num_turns | num) | \($r.total_cost_usd | num) | \(($r.duration_ms // null) | if type == "number" then (. / 1000 | round | tostring) else "?" end) | \($denied | length) |",
      "",
      (if ($calls | length) > 0 then "Tool calls (\($calls | length)): " + ($calls | counts) else "No tool calls recorded." end),
      "",
      (if ($denied | length) > 0 then "Denied: " + ($denied | counts) else "No denied tool calls." end),
      "@@DENIED@@" + ($denied | unique | join("; "))
    ] | .[]
' "$execution")"

# The cost split per model, from the result's token totals priced at the
# base commit's catalogue rates (microcents per million tokens, so dollars =
# tokens × rate / 1e14). Cache writes are at the 5-minute rate, plus the 1-hour
# rate for any 1-hour writes. A model the catalogue doesn't price shows "?".
split="$(jq -n -r --slurpfile snap <(git show HEAD:catalog/snapshot.json) '
  def safe($re): if type == "string" and test($re) then . else "other" end;
  def usd: "$" + (. * 100 | round / 100 | tostring);
  def tok: if . >= 1e6 then (. / 1e4 | round / 100 | tostring) + "M" else (. / 1e3 | round | tostring) + "k" end;
  ($snap[0].providers[] | select(.provider == "anthropic") | .offerings | map({key: .id, value: .pricing.default.base}) | from_entries) as $rates
  | [inputs] | map(if type == "array" then .[] else . end)
  | (map(select(.type == "result")) | last | .modelUsage // {}) | to_entries
  | if length == 0 then "No per-model usage recorded." else
      "| Model | Uncached input | Re-reading (cache reads) | Cache writes | Output | Total (CLI) |",
      "|---|---|---|---|---|---|",
      (.[] | (.key | sub("\\[.*$"; "") | safe("^[a-z0-9.-]{1,60}$")) as $m | .value as $u
        | ($rates[$m] // $rates[$m | sub("-[0-9]{8}$"; "")]) as $b
        | ($u.cacheCreationEphemeral1hInputTokens // 0) as $w1
        | ($u.cacheCreationEphemeral5mInputTokens // (($u.cacheCreationInputTokens // 0) - $w1)) as $w5
        | def cost($n; $rate): if $b == null then "?" else ($n * $rate / 1e14 | usd) end;
          "| \($m) | \(cost($u.inputTokens // 0; $b.input_microcents_per_million)) (\($u.inputTokens // 0 | tok)) | \(cost($u.cacheReadInputTokens // 0; $b.cached_input_microcents_per_million)) (\($u.cacheReadInputTokens // 0 | tok)) | \(if $b == null then "?" else (($w5 * $b.cache_creation_5m_microcents_per_million + $w1 * $b.cache_creation_1h_microcents_per_million) / 1e14 | usd) end) (\($w5 + $w1 | tok)) | \(cost($u.outputTokens // 0; $b.output_microcents_per_million)) (\($u.outputTokens // 0 | tok)) | \($u.costUSD // 0 | usd) |")
    end
' "$execution" 2>/dev/null || echo "No cost split: the usage couldn't be read.")"

denied="$(grep '^@@DENIED@@' <<<"$stats" | sed 's/^@@DENIED@@//')"
{
  echo "### Agent run"
  echo
  grep -v '^@@DENIED@@' <<<"$stats"
  echo
  echo "### Cost split"
  echo
  echo "$split"
  echo
  echo "### Report"
  echo
  if [[ -s "$report" ]] && jq -e 'type == "object"' "$report" >/dev/null 2>&1; then
    jq -r '
      def safe($re): if type == "string" and test($re) then . else "other" end;
      "| Changes | Rows for a person | Skipped |", "|---|---|---|",
      "| \(.changes // [] | length) | \(.needs_human // [] | length) | \(.skipped // [] | length)\(
        if (.skipped // [] | length) > 0
        then " (" + (.skipped | map(.reason | safe("^[a-z_]{1,40}$")) | group_by(.) | map("\(.[0]) \(length)") | join(", ")) + ")"
        else "" end) |"' "$report"
  else
    echo "No usable report."
  fi
} >>"$summary"

if [[ -n "$denied" ]]; then
  echo "::warning title=Denied tool calls::$denied"
fi
