"""The reconcile judge's "check-first" pack, with no model (AI-2549 PoC).

Anthropic only for now: the page ids below are that vendor's gate pages.
The production form belongs in cmd/catalog-gate, in Go.

For each Claude offering on the anthropic, aws.bedrock and gcp.vertex
providers, look for each checkable value (prices, token limits, lifecycle
dates, release and knowledge dates) on the gate's page text:
  - on the offering's own per-model page: anywhere on the page;
  - on the host's shared pages: only on a line that also names the model.
Values found are "confirmed"; the rest are "unconfirmed" and go to the pack
with the lines that name the model. Efforts, capabilities and modalities are
not checked: their rows always go to the pack for the judge.

Usage: check-first.py GATE_TEXT_DIR SNAPSHOT.json [--perturb] [--pack OUT.md]
Prints a JSON summary; --pack writes the judge's pack as Markdown.
"""
import json, re, sys, os, datetime, calendar

text_dir, snap_path = sys.argv[1], sys.argv[2]
perturb = "--perturb" in sys.argv
pack_out = sys.argv[sys.argv.index("--pack") + 1] if "--pack" in sys.argv else None

pages = {f[:-4]: open(os.path.join(text_dir, f), encoding="utf-8", errors="replace").read()
         for f in os.listdir(text_dir) if f.endswith(".txt")}
def _norm(t):
    t = re.sub(r"(\d+\.\d*?[1-9])0+(?!\d)", r"\1", t)
    return re.sub(r"(\d+)\.0+(?!\d)", r"\1", t)
pages = {k: _norm(v) for k, v in pages.items()}

HOSTS = {
    "anthropic": ("anthropic-model-", ["anthropic-pricing", "anthropic-models", "anthropic-deprecations",
                                       "anthropic-features", "anthropic-effort", "anthropic-tool-search"]),
    "aws.bedrock": ("bedrock-card-", ["aws-price-list", "bedrock-lifecycle", "bedrock-lifecycle-legacy",
                                      "bedrock-model-cards"]),
    "gcp.vertex": ("vertex-model-", ["vertex-pricing", "vertex-claude", "vertex-locations"]),
}
WHOLE = ["anthropic-deprecations", "bedrock-lifecycle", "bedrock-lifecycle-legacy"]  # lifecycle pages, whole
FACT_PAGES = [p for p in pages if p.startswith("anthropic-")]

FAM = re.compile(r"(fable|opus|sonnet|haiku|mythos)-(\d+)(?:-(\d)(?!\d))?")

def family(model_id):
    m = FAM.search(model_id)
    if not m:
        return None
    fam, major, minor = m.groups()
    return fam, major, minor

def key(f):
    fam, major, minor = f
    return f"{fam}-{major}" + (f"-{minor}" if minor else "")

def name_re(f):
    fam, major, minor = f
    ver = major + (r"[.\-]" + minor if minor else "")
    return re.compile(rf"{fam}[ \-]?{ver}(?![.\-]?\d)", re.I)

# ---- value renderings -------------------------------------------------------
def num_variants(x):
    out = {f"{x:g}", f"{x:.2f}", f"{x:.3f}".rstrip("0").rstrip(".")}
    if x == int(x):
        out.add(f"{int(x)}.0"); out.add(f"{int(x)}.00")
    return out

def price_variants(microcents):
    usd = microcents / 1e8  # per million tokens
    vs = {"$" + v for v in num_variants(usd)}
    vs |= {"$" + v for v in num_variants(usd / 1000)}  # per 1K tokens (Bedrock)
    vs |= {"\t" + v for v in num_variants(usd)}  # AWS price list: tab-separated, no $
    return vs

def token_variants(n):
    vs = {str(n), f"{n:,}"}
    if n % 1_000_000 == 0:
        m = n // 1_000_000
        vs |= {f"{m}M", f"{m}m", f"{m} million", f"{m}-million"}
    if n % 1000 == 0:
        k = n // 1000
        vs |= {f"{k}K", f"{k}k", f"{k} K", f"{k},000"}
    if n % 1024 == 0:
        vs.add(f"{n // 1024}K")
    return vs

def date_variants(s, month_only=False):
    d = datetime.date.fromisoformat(s)
    mon, mo3 = d.strftime("%B"), d.strftime("%b")
    vs = {f"{mon} {d.year}", f"{mo3} {d.year}", f"{mo3}. {d.year}"} if month_only else set()
    vs |= {s, f"{mon} {d.day}, {d.year}", f"{mo3} {d.day}, {d.year}", f"{mo3}. {d.day}, {d.year}",
           f"{d.day} {mon} {d.year}", f"{d.day} {mo3} {d.year}", f"{d.month}/{d.day}/{d.year}",
           f"{d.year}/{d.month:02d}/{d.day:02d}"}
    return vs

def found(variants, text):
    for v in variants:
        for m in re.finditer(re.escape(v), text):
            a, b = m.start(), m.end()
            before = text[a - 1] if a else " "
            after = text[b] if b < len(text) else " "
            if before.isdigit() or before == "." and v[0].isdigit():
                continue
            if after.isdigit() or (after in ".," and b + 1 < len(text) and text[b + 1].isdigit()):
                continue
            return True
    return False

ANY = re.compile(r"(fable|opus|sonnet|haiku|mythos)[ \-]?\d", re.I)
EVIDENCE_SKIP = {"anthropic-tool-search", "anthropic-features"}  # grep these for capabilities

def strict_lines(page, nre):
    """Evidence for the judge: only the lines that name the model."""
    return [] if page in EVIDENCE_SKIP else [l for l in pages.get(page, "").split("\n") if nre.search(l)]

def lines_naming(page, nre):
    out, mine = [], False
    for l in pages.get(page, "").split("\n"):
        if ANY.search(l):
            mine = bool(nre.search(l))
        elif l.startswith("#") or not l.strip():
            mine = False
        if mine:
            out.append(l)
    return out

# ---- what to check ------------------------------------------------------------
def checks_for(prov, o):
    out = []
    def walk_pricing(card, where):
        for tier, rates in (card or {}).items():
            if isinstance(rates, dict) and any(k.endswith("per_million") for k in rates):
                for k, v in rates.items():
                    if k.endswith("per_million") and isinstance(v, int) and v > 0:
                        out.append((f"pricing.{where}.{tier}.{k}", "price", v))
            elif isinstance(rates, list):
                for i, r in enumerate(rates):
                    walk_pricing(r if isinstance(r, dict) else {}, f"{where}.{tier}[{i}]")
    pr = o.get("pricing", {})
    walk_pricing(pr.get("default", {}), "default")
    for ov in pr.get("overrides", []) or []:
        label = "+".join(f"{k}={v}" for k, v in ov.items() if k != "rate_card")
        walk_pricing(ov.get("rate_card", {}), "override:" + label)
    for k in ("max_input_tokens", "max_output_tokens"):
        if (o.get("constraints") or {}).get(k):
            out.append((f"constraints.{k}", "tokens", o["constraints"][k]))
    for k, v in (o.get("lifecycle") or {}).items():
        if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            out.append((f"lifecycle.{k}", "date", v))
    return out

RATIOS = {"cached_input_microcents_per_million": 0.1, "cache_creation_5m_microcents_per_million": 1.25,
          "cache_creation_1h_microcents_per_million": 2.0}

def variants(kind, v):
    return {"price": price_variants, "tokens": token_variants}.get(kind, date_variants)(v)

def bump(kind, v):
    """One plausible step away from the true value."""
    if kind == "price":
        return int(round(v * 1.2 / 1e6) * 1e6) if v >= 5e6 else v * 2
    if kind == "tokens":
        return v * 2 if v < 1_000_000 else v // 2
    d = datetime.date.fromisoformat(v)
    if kind == "month":
        y, m = (d.year, d.month - 1) if d.month > 1 else (d.year - 1, 12)
        return f"{y}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"
    return (d + datetime.timedelta(days=7)).isoformat()

# ---- run ----------------------------------------------------------------------
snap = json.load(open(snap_path))
facts = snap["facts"]
results, pack, packed_lines = [], [], set()

def add_pack(page, ls):
    for l in ls:
        if (page, l) not in packed_lines:
            packed_lines.add((page, l)); pack.append(f"[{page}] {l}")

for p in snap["providers"]:
    prov = p["provider"]
    if prov not in HOSTS:
        continue
    own_prefix, shared = HOSTS[prov]
    for o in p["offerings"]:
        if not o["model"].startswith("anthropic/"):
            continue
        f = family(o["id"]) or family(o["model"])
        if not f:
            continue
        nre = name_re(f)
        own = pages.get(own_prefix + key(f), "")
        shared_lines = "\n".join(l for s in shared for l in lines_naming(s, nre))
        any_unconfirmed = False
        entries = checks_for(prov, o)
        truth = {field: v for field, kind, v in entries}
        KW = {"constraints.max_input_tokens": r"context|input", "constraints.max_output_tokens": r"output"}
        def where(field):
            if field in KW:  # a token limit counts only on a line about that limit
                rx = re.compile(KW[field], re.I)
                pick = lambda t: "\n".join(l for l in t.split("\n") if rx.search(l))
                return pick(own), pick(shared_lines)
            return own, shared_lines
        def hit(field, kind, val):
            a, b = where(field)
            return found(variants(kind, val), a) or found(variants(kind, val), b)
        direct = {field: hit(field, kind, v) for field, kind, v in entries}

        def derived_ok(field, val, conf):
            """A rate the pages give only as a standard ratio: cache rates from the
            same card's input rate, a regional card from the default card."""
            card, _, rk = field.rpartition(".")
            inp = f"{card}.input_microcents_per_million"
            for rkey, ratio in RATIOS.items():
                if rk == rkey and conf.get(inp) and round(truth[inp] * ratio) == val:
                    return True
            if ".override:" in "." + card or card.startswith("pricing.override:"):
                dflt = re.sub(r"^pricing\.override:[^.]*\.", "pricing.default.", field)
                if conf.get(dflt) and round(truth[dflt] * 1.1) == val:
                    return True
            return False

        conf = dict(direct)
        for _ in range(3):  # default → override → override cache rates
            for field, kind, v in entries:
                if not conf[field] and kind == "price" and derived_ok(field, v, conf):
                    conf[field] = "ratio"
        for field, kind, v in entries:
            results.append(dict(prov=prov, id=o["id"], field=field, value=v, perturbed=False,
                                ok=bool(conf[field]), how=("ratio" if conf[field] == "ratio" else "direct")))
            if not conf[field]:
                any_unconfirmed = True
            if perturb:
                val = bump(kind, v)
                ok = hit(field, kind, val)
                if not ok and kind == "price":
                    ok = derived_ok(field, val, conf)
                results.append(dict(prov=prov, id=o["id"], field=field, value=val, perturbed=True, ok=ok))
        # rows the judge always sees: effort / capability lines naming the model
        add_pack("anthropic-effort", strict_lines("anthropic-effort", nre))
        if any_unconfirmed:
            add_pack(own_prefix + key(f), [l for l in own.split("\n") if l.strip()][:0] or
                     [l for l in own.split("\n") if re.search(r"\$|token|context|output|date|deprecat|retire", l, re.I)])
            for s in shared:
                add_pack(s, strict_lines(s, nre))

# model facts: release and knowledge dates, checked on every anthropic page line naming the model
for mid, fct in facts.items():
    if not mid.startswith("anthropic/"):
        continue
    f = family(mid)
    if not f:
        continue
    nre = name_re(f)
    own = pages.get("anthropic-model-" + key(f), "")
    shared_lines = "\n".join(l for s in FACT_PAGES for l in lines_naming(s, nre))
    for field, kind in (("released", "date"), ("knowledge", "month")):
        if not fct.get(field):
            continue
        vals = [fct[field]] + ([bump(kind, fct[field])] if perturb else [])
        for i, val in enumerate(vals):
            vs = date_variants(val, month_only=(kind == "month"))
            ok = found(vs, own) or found(vs, shared_lines)
            results.append(dict(prov="facts", id=mid, field=field, value=val, perturbed=bool(i), ok=ok, own=bool(own)))
            if not ok and not i:
                add_pack("anthropic-model-" + key(f), [l for l in own.split("\n") if re.search(r"release|cutoff|knowledge|20\d\d", l, re.I)])

lifecycle = [f"=== {w} (whole)\n{pages[w]}" for w in WHOLE if w in pages]

real = [r for r in results if not r["perturbed"]]
pert = [r for r in results if r["perturbed"]]
summary = dict(
    checked=len(real), confirmed=sum(r["ok"] for r in real),
    unconfirmed=[f'{r["prov"]}/{r["id"]} {r["field"]}={r["value"]}' for r in real if not r["ok"]],
    perturbed=len(pert), false_confirmed=[f'{r["prov"]}/{r["id"]} {r["field"]}={r["value"]}' for r in pert if r["ok"]],
    pack_chars=sum(len(x) + 1 for x in pack) + sum(len(x) for x in lifecycle), raw_chars=sum(len(t) for t in pages.values()),
)
def show(field, v):
    if field.startswith("pricing."):
        return f"${v / 1e8:g} per MTok"
    return f"{v:,}" if isinstance(v, int) else str(v)

# Claude model names on the pages that no catalogue entry has.
known = {key(family(o["model"]) or family(o["id"])) for p in snap["providers"] if p["provider"] in HOSTS
         for o in p["offerings"] if o["model"].startswith("anthropic/") and (family(o["model"]) or family(o["id"]))}
known |= {key(family(m)) for m in facts if m.startswith("anthropic/") and family(m)}
seen = {}
for pid, t in pages.items():
    for m in re.finditer(r"Claude (Fable|Opus|Sonnet|Haiku|Mythos) (\d+)(?:\.(\d))?(?![.\d])", t):
        fam, major, minor = m.group(1).lower(), m.group(2), m.group(3)
        if int(major) >= 4:
            seen.setdefault(key((fam, major, minor)), set()).add(pid)
unknown = {k: sorted(v) for k, v in seen.items() if k not in known}

if pack_out:
    un = [r for r in real if not r["ok"]]
    head = [
        "# Check-first pack (no model)",
        "",
        f"A script compared {len(real)} catalogue values (prices, token limits, lifecycle dates, release dates,",
        "knowledge cutoffs) with the gate's page text. A value counts as confirmed when it appears on the",
        "offering's own page, or in the rows of a shared page that name the model, or equals a confirmed rate",
        "times the standard ratio (cache read 0.1, 5-minute write 1.25, 1-hour write 2, US region 1.1).",
        f"{len(real) - len(un)} were confirmed: treat them as checked and don't look them up again.",
        "Not checked here: efforts, capabilities, modalities, locations, replacements and new models.",
        "Page ids in brackets are files in .reconcile/gate/text/; their URLs are in .reconcile/gate/fingerprints.json.",
        "",
        f"## Unconfirmed values ({len(un)})",
        "",
    ] + [f"- {r['prov']} `{r['id']}` {r['field']} = {show(r['field'], r['value'])}" for r in un] + [
        "",
        "## Claude model names on the pages with no catalogue entry",
        "",
    ] + ([f"- {k}: {', '.join(v)}" for k, v in sorted(unknown.items())] or ["- none"]) + [
        "",
        "## Evidence: effort rows, and the lines naming each model with an unconfirmed value",
        "",
    ]
    # Evidence in files of at most 45k chars, so each stays under Read's size limit.
    head = head[:-3] + ["Evidence (effort rows, and the lines naming each model with an unconfirmed value) is in",
                        "the pack-evidence-N.md files next to this one; the lifecycle pages are in pack-lifecycle.md."]
    open(pack_out, "w").write("\n".join(head) + "\n")
    chunks, cur = [], []
    for l in pack:
        if cur and sum(len(x) + 1 for x in cur) + len(l) > 45000:
            chunks.append(cur); cur = []
        cur.append(l)
    chunks += [cur] if cur else []
    for n, c in enumerate(chunks, 1):
        open(re.sub(r"(\.md)?$", f"-evidence-{n}.md", pack_out, count=1), "w").write(
            f"# Evidence {n} of {len(chunks)} (no model)\n\n" + "\n".join(c) + "\n")
    # The lifecycle pages whole, in a file of their own so each stays under Read's size limit.
    open(re.sub(r"(\.md)?$", "-lifecycle.md", pack_out, count=1), "w").write(
        "# Lifecycle pages, whole (no model)\n\n" + "\n\n".join(lifecycle) + "\n")
print(json.dumps(summary, indent=1))
