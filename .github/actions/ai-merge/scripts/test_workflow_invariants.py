"""Pins the isolation properties of the agent job in the enrolled repo's
workflow, so a future edit cannot quietly re-enable code execution. Skips
where there is no agent job (e.g. the canonical mechanism repo)."""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
WF = os.path.normpath(
    os.path.join(HERE, "..", "..", "..", "workflows", "ai-approved-merge.yml")
)


def _wf():
    if not os.path.exists(WF):
        return None
    s = open(WF).read()
    return s if "claude-code-action" in s else None


def test_agent_job_isolation_flags():
    s = _wf()
    if s is None:
        return
    for must in (
        "pull_request_target:",  # definitions come from the base branch
        "persist-credentials: false",  # PR checkout carries no token
        "--disallowedTools",
        "Bash",  # never executes anything
        "WebFetch",
        "WebSearch",  # no network egress via tools
        "mcp__github__",  # no GitHub-side actions via the Claude App
        "--setting-sources user",  # PR's .claude/settings.json hooks never load
        "--strict-mcp-config",  # PR's .mcp.json never spawns servers
        "CLAUDE_CODE_SAFE_MODE",  # CLAUDE.md/plugins/skills/hooks/MCP off
        "claude-code-action/base-action@",  # the bare harness: no GitHub bot behaviour, no MCP
        "prompt_file:",  # prompt from a file written by trusted base code
        "claude_env:",
        "--max-turns",
        "Read(./pr/**)",  # Read (and best-effort Grep/Glob/LS) scoped to the PR
        "Read(//proc/**)",  # ... and explicitly denied from process env
        "Read(~/.*/**)",  # dotfiles in HOME denied...
        "Read(~/work/_temp/**)",  # ...and the runner's own temp/actions dirs
        "Read(//etc/**)",
        "PR head moved",  # superseded runs skip via the LIVE head, not job results
        "checks: read",  # the CI gate queries check runs in the trusted job
        "ci_token:",
        "own_check_names:",
        "timeout-minutes:",
        "actions/upload-artifact@",
        "actions/download-artifact@",
    ):
        assert must in s, f"agent job must contain: {must}"


def test_agent_job_has_no_approval_credentials():
    s = _wf()
    if s is None:
        return
    agent = s.split("  agent:", 1)[1].split("  approve:", 1)[0]
    assert "AI_MERGE_APP_PRIVATE_KEY" not in agent and "AI_MERGE_APP_ID" not in agent
    assert "create-github-app-token" not in agent
    # the full claude-code-action (GitHub bot behaviour) must never be used here
    assert "uses: anthropics/claude-code-action@" not in agent


def test_approve_job_requires_agent_and_always_runs():
    s = _wf()
    if s is None:
        return
    approve = s.split("  approve:", 1)[1]
    assert "needs: agent" in approve and "always()" in approve
    assert "verdict_path:" in approve and "run_id:" in approve


def test_ci_wait_ignores_exactly_our_own_jobs():
    s = _wf()
    if s is None:
        return
    import re
    import yaml

    wf = yaml.safe_load(s)
    job_names = {j.get("name") for j in wf["jobs"].values()}
    ignored = set(re.findall(r'--ignore-check "([^"]+)"', s))
    assert ignored == job_names, (
        f"--ignore-check must list exactly the job names: {ignored} vs {job_names}"
    )


def test_model_call_is_gated_on_precheck_and_ci_wait_is_bounded():
    s = _wf()
    if s is None:
        return
    agent = s.split("  agent:", 1)[1].split("  approve:", 1)[0]
    assert "precheck.py" in agent
    run_agent = agent.split("- name: Run the review agent", 1)[1]
    assert "steps.precheck.outputs.eligible == 'true'" in run_agent.split("uses:", 1)[0]
    assert (
        "steps.precheck.outputs.engine == 'agent-action'"
        in run_agent.split("uses:", 1)[0]
    )
    # the model only runs when CI passed (the trusted job would refuse otherwise)
    assert (
        "steps.envelope.outputs.ci_status == 'passed'" in run_agent.split("uses:", 1)[0]
    )
    assert "--wait-seconds" in agent and "timeout-minutes: 35" in agent
    # the CI wait must run for EVERY engine (single-call approvals depend on it)
    wait = agent.split("- name: Wait for CI", 1)[1].split("- name:", 1)[0]
    assert "steps.precheck.outputs.engine" not in wait
    # stale runs are detected from the live head, not from needs.agent.result
    assert "needs.agent.result" not in s


def test_deny_rules_do_not_cover_the_workspace():
    # The GitHub-hosted workspace is /home/runner/work/<repo>/<repo>. Deny rules
    # beat allow rules, so ANY deny that matches HOME or /home wholesale would
    # block Read(./pr/**) and the agent could read nothing (fails closed, but the
    # engine would abstain on every PR). Pin the interaction, not just presence.
    s = _wf()
    if s is None:
        return
    import re

    denies = re.search(r'--disallowedTools "([^"]+)"', s).group(1).split(",")
    reads = [d for d in denies if d.startswith("Read(")]
    blanket = [
        d
        for d in reads
        if d
        in (
            "Read(~/**)",
            "Read(//home/**)",
            "Read(//home/runner/**)",
            "Read(~/work/**)",
            "Read(./**)",
            "Read(**)",
        )
    ]
    assert not blanket, f"deny rules would block the workspace: {blanket}"
    for d in reads:
        inner = d[len("Read(") : -1]
        assert (
            inner.startswith("//")
            and not inner.startswith("//home")
            or inner.startswith("~/.")
            or inner.startswith("~/work/_")
            or inner.startswith("~/runners/")
            or inner.startswith("./.git")
            or inner.startswith("./pr/.git")
        ), f"unexpected deny shape: {d}"


def test_own_check_names_match_job_names():
    s = _wf()
    if s is None:
        return
    import re
    import yaml

    wf = yaml.safe_load(s)
    job_names = {j.get("name") for j in wf["jobs"].values()}
    m = re.search(r'own_check_names: "([^"]+)"', s)
    # '|'-separated: job names contain commas
    assert m and set(m.group(1).split("|")) == job_names, (m and m.group(1), job_names)


def test_no_inline_expressions_in_run_blocks():
    # Trusted values or not, ${{ }} inside run: is the pattern we removed everywhere.
    s = _wf()
    if s is None:
        return
    import yaml

    wf = yaml.safe_load(s)
    offenders = []
    for jname, job in wf["jobs"].items():
        for st in job.get("steps", []):
            run = st.get("run")
            if run and "${{" in run:
                # allowed: steps.* / env.* / github.run_id style outputs already used via env elsewhere?
                bad = [
                    ln.strip()
                    for ln in run.splitlines()
                    if "${{" in ln
                    and "github.repository" in ln
                    or "${{" in ln
                    and "pull_request.number" in ln
                    and "github.event" in ln
                ]
                offenders += [f"{jname}: {b}" for b in bad]
    assert not offenders, offenders


def test_retarget_triggers_and_plain_edits_do_not():
    s = _wf()
    if s is None:
        return
    import yaml

    wf = yaml.safe_load(s)
    types = (
        wf[True]["pull_request_target"]["types"]
        if True in wf
        else wf["on"]["pull_request_target"]["types"]
    )
    assert "edited" in types and "ready_for_review" in types
    # every job gate that evaluates must ignore edits that did not change the base
    for jname in ("agent", "approve", "explain-skip"):
        cond = wf["jobs"][jname]["if"]
        assert (
            "github.event.action != 'edited' || github.event.changes.base != null"
            in cond
        ), jname


def test_explain_skip_job_is_comment_only():
    s = _wf()
    if s is None:
        return
    job = s.split("  explain-skip:", 1)[1]
    assert "base.ref != github.event.repository.default_branch" in job
    assert "ai-approved-merge -->" in job and "not evaluated" in job
    for forbidden in (
        "event=APPROVE",
        "gh pr merge",
        "actions/checkout",
        "claude-code-action",
    ):
        assert forbidden not in job, forbidden


def test_reconciler_sweep_exists_and_is_label_only():
    # Automatic base changes fire no pull_request event, so a scheduled sweep
    # must exist, and it may only read PRs/comments and add ONE label.
    s = _wf()
    if s is None:
        return
    import yaml

    wf = yaml.safe_load(s)
    on = wf[True] if True in wf else wf["on"]
    assert "schedule" in on and "workflow_dispatch" in on
    assert "sweep" in wf["jobs"]
    job = s.split("  sweep:", 1)[1]
    assert "ai-merge-head:" in job and "ai-merge-reevaluate" in job
    for forbidden in (
        "event=APPROVE",
        "gh pr merge",
        "actions/checkout",
        "claude-code-action",
        "--method PATCH",
        "--method DELETE",
        "--method PUT",
    ):
        assert forbidden not in job, forbidden
    # PR-event jobs never run on the schedule
    for jname in ("agent", "approve", "explain-skip"):
        assert (
            "github.event_name == 'pull_request_target'" in wf["jobs"][jname]["if"]
        ), jname
    # and the gates accept the sweep's label as a re-trigger, but not its removal
    for jname in ("agent", "approve"):
        cond = wf["jobs"][jname]["if"]
        assert (
            "github.event.action == 'labeled' && github.event.label.name == 'ai-merge-reevaluate'"
            in cond
        )
    # the reconcile bot's agent-written PRs never reach AI approval, by author
    # or by branch, whatever their labels or draft state
    for jname in ("agent", "approve"):
        cond = wf["jobs"][jname]["if"]
        assert "github.event.pull_request.user.login != 'vbotbuildovich'" in cond, jname
        assert (
            "!startsWith(github.event.pull_request.head.ref, 'bot/reconcile-models')"
            in cond
        ), jname


def test_audit_carries_head_marker_for_the_sweep():
    import audit

    body = audit.render(
        {
            "eligible": True,
            "reasons": [],
            "engine": "agent-action",
            "ci_status": "passed",
        },
        None,
        {"approve": False, "reasons": ["x"]},
        "http://run",
        dry_run=True,
        head_sha="abc123",
    )
    assert audit.head_marker("abc123") in body


def test_mechanism_and_config_come_from_the_default_branch_tip():
    # pull_request.base.sha is a snapshot taken when the PR was last pushed; using it
    # pins every open PR to an old mechanism version until the author rebases (seen
    # live on #249: Config version 10 ran after version 11 was on main). The mechanism,
    # prompt and config must come from the TIP of the default branch, by name.
    s = _wf()
    if s is None:
        return
    import yaml

    wf = yaml.safe_load(s)
    assert "github.event.pull_request.base.sha" not in s.replace(
        "# field is a snapshot", ""
    ) or all(
        "base.sha" in ln and ln.strip().startswith("#")
        for ln in s.splitlines()
        if "base.sha" in ln
    )
    for jname in ("agent", "approve"):
        checkouts = [
            st
            for st in wf["jobs"][jname]["steps"]
            if str(st.get("uses", "")).startswith("actions/checkout")
            and "head.sha" not in str(st.get("with", {}).get("ref", ""))
        ]
        assert checkouts, jname
        for st in checkouts:
            assert (
                st["with"]["ref"] == "${{ github.event.repository.default_branch }}"
            ), (jname, st["with"]["ref"])
    assert "base_sha: ${{ steps.present.outputs.mechanism_sha }}" in s
    assert "BASE_SHA: ${{ steps.present.outputs.mechanism_sha }}" in s


def test_older_bot_reviews_are_hidden_as_outdated():
    # Each approval is a new review that carries the full audit body, so the
    # older ones must be minimized (OUTDATED) or the PR fills up with copies.
    # The review this run posted must stay visible.
    import yaml

    action = os.path.join(HERE, "..", "action.yml")
    steps = yaml.safe_load(open(action))["runs"]["steps"]
    approve = next(st for st in steps if st.get("id") == "approve")
    assert "review_id=" in approve["run"]
    hide = [st for st in steps if "minimizeComment" in st.get("run", "")]
    assert len(hide) == 1, "expected one step that minimizes older bot reviews"
    st = hide[0]
    assert "always()" in st["if"] and "dry_run" in st["if"]
    assert "OUTDATED" in st["run"]
    assert "steps.approve.outputs.review_id" in st["env"]["KEEP"]
