# The current catalogue values for one vendor's models, one line per offering,
# read from catalog/snapshot.json, so the reconcile agent compares pages
# against a short list instead of reading every models.go whole. Every field
# is printed except the ones the header names. Offerings that differ only in
# their id (Bedrock's regional profiles) share one line.
# Usage: jq -r --arg prefix anthropic/claude- -f catalog-view.jq catalog/snapshot.json

# microcents per million tokens -> dollars per million tokens; -1 is
# pricing.RateFree, a rate that is intentionally zero.
def usd: if . == -1 then "free" else "$" + (. / 100000000 | tostring) end;

# Short names for the longest, most repeated keys; the header lists them.
def short: {
  "input": "in", "output": "out", "cached_input": "read",
  "cache_creation_5m": "w5m", "cache_creation_1h": "w1h",
  "max_input_tokens": "max_in", "max_output_tokens": "max_out",
  "supported_params": "params", "min_context_tokens": "above"
}[.] // .;

# A compact rendering: false, null and empty values are left out, rates are
# printed in dollars, an object whose values are all true (capabilities) is
# printed as the list of its keys, and a rate card's lone "base" is unwrapped.
def render:
  if type == "object" then
    with_entries(select(.value != false and .value != null and .value != [] and .value != {}))
    | if length > 0 and all(.[]; . == true) then "[" + (keys_unsorted | join(",")) + "]"
      elif keys == ["base"] then .base | render
      else to_entries
        | map(if (.key | endswith("_microcents_per_million"))
              then "\(.key | sub("_microcents_per_million$"; "") | short)=\(.value | usd)"
              else "\(.key | short)=\(.value | render)" end)
        | "{" + join(" ") + "}" end
  elif type == "array" then "[" + (map(render) | join(",")) + "]"
  else tostring end;

def left_out: ["wire_apis", "display_name", "aliases", "attributes"];

"# Current catalogue values for \($prefix)* models, generated from catalog/snapshot.json.",
"# Prices are $ per million tokens (free: intentionally zero). Left out: \(left_out | join(", ")),",
"# the facts' publisher and description, location data",
"# (providers/vertex/locations.go, providers/bedrock/cross_region.go), and every field",
"# that is false or empty: a capability not shown is false. Short names: in, out, read",
"# (cached input), w5m and w1h (cache writes), max_in, max_out, params (supported_params),",
"# above (a bracket's min_context_tokens); a rate card with only a base is printed as its base.",
"",
"## Facts (catalog/facts_data.go)",
(.facts | to_entries[] | select(.key | startswith($prefix))
  | "\(.key) \(.value | del(.display_name, .publisher, .description) | render)"),
(.providers[] | .provider as $p
  | [.offerings[] | select(.model | startswith($prefix))] as $offerings
  | select($offerings | length > 0)
  | "",
    "## \($p)",
    ($offerings
      | map({id, rest: (del(.id) | del(.[left_out[]]) | render)})
      | group_by(.rest) | sort_by(.[0].id)
      | .[] | "\(map(.id) | join(", ")) \(.[0].rest)"))
