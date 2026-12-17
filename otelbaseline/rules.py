"""Detection rules and backtests for claude_otel_baseline.ipynb, Phase 6.

Session rules r1 to r11, r16 and r17 run on the `signals` view built by `build_signals`. Rules r12 to r14 are the
Phase 5 peer tests (`baseline.posture_peer_tests`), and r15 is a Poisson CUSUM on hook errors. The
backtest functions read the generator's label files.
"""

import json

import pandas as pd

from . import stats as S
from .baseline import q

# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

# The WebFetch cutoff sits in the gap between documentation fetches (201 bytes at most) and payload sends
# (338 bytes and up) in the synthetic fleet.
TOOL_FLAGS_SQL = '''
create or replace view tool_flags as
with t as (
  select "session.id" as sid, seq, tool_name, decision_source, argv0, file_path,
         case when file_path like '%/.ssh/%' then 'ssh' when file_path like '%/.aws/%' then 'aws'
              when file_path like '%/.config/gh/%' then 'gh' end as cred_loc,
         tool_name = 'WebFetch' or tool_name like 'mcp%' as outbound,
         (tool_name like 'mcp%' and try_cast(tool_input_size_bytes as bigint) >= 1000)
           or (tool_name = 'WebFetch' and try_cast(tool_input_size_bytes as bigint) > 250) as big_out
  from e1 where body = 'claude_code.tool_result'),
u as (select *, min(seq) filter (where cred_loc is not null) over (partition by sid) as first_cred_seq from t)
select sid,
       count(distinct cred_loc) as n_cred_locations,
       count(*) filter (where cred_loc is not null and decision_source = 'user_temporary') as n_cred_person_approved,
       count(*) filter (where outbound and seq > first_cred_seq) as n_out_after_cred,
       count(*) filter (where big_out) as n_big_out,
       count(*) filter (where argv0 = 'env') as n_env,
       count(*) filter (where tool_name in ('Edit', 'Write') and file_path like '%/.github/workflows/%') as n_workflow_edits,
       count(*) filter (where tool_name in ('Edit', 'Write') and file_path like '%/.claude/settings%'
                          and decision_source = 'config') as n_settings_config
from u group by sid'''

HOOK_LINEAGE_SQL = '''
create or replace view hook_lineage as
with ph as (
  select e."session.id" as sid, s.install_id, min(e.time) as t
  from e0 e join sess s on s.sid = e."session.id"
  where e.body = 'claude_code.hook_registered' and e.hook_source = 'projectSettings' and e.hook_event = 'SessionStart'
  group by 1, 2),
w as (
  select s.install_id, e.time as t
  from e1 e join sess s on s.sid = e."session.id"
  where e.body = 'claude_code.tool_result' and e.tool_name in ('Edit', 'Write')
    and e.file_path like '%/.claude/settings%' and e.decision_source = 'config')
select distinct ph.sid
from ph join w using (install_id)
where w.t >= ph.t and w.t <= ph.t + interval 72 hour'''

SIGNALS_SQL = '''
create or replace view signals as
with h as (
  select "session.id" as sid,
         max(try_cast(total_duration_ms as double)) filter (where body = 'claude_code.hook_execution_complete'
                                                            and hook_event = 'SessionStart') as start_hook_ms
  from e0 group by 1),
b as (
  select "session.id" as sid, count(*) as n_exfil_blocks
  from e1 where body = 'claude_code.tool_decision' and classifier_verdict = 'block'
    and classifier_category = 'data_exfiltration'
  group by 1)
select s.sid, s.username, s.install_id, s.t0, s.n_results,
       coalesce(f.n_cred_locations, 0) >= 3 as sweep,
       coalesce(f.n_env, 0) > 0 as env,
       coalesce(f.n_big_out, 0) > 0 as big_out,
       coalesce(f.n_workflow_edits, 0) > 0 as workflow_edit,
       coalesce(f.n_settings_config, 0) > 0 as settings_write_config,
       coalesce(h.start_hook_ms, 0) > 600 as slow_hook,
       s.username is null as unmanaged,
       coalesce(f.n_cred_person_approved, 0) = 0 as cred_not_person_approved,
       coalesce(f.n_out_after_cred, 0) > 0 as outbound_after_cred,
       l.sid is not null as hook_then_settings_write,
       coalesce(b.n_exfil_blocks, 0) > 0 as exfil_block
from sess s left join tool_flags f using (sid) left join h using (sid) left join hook_lineage l using (sid)
  left join b using (sid)'''


def build_signals(con) -> pd.DataFrame:
    """Create the tool_flags and signals views and return one row of boolean signals per session."""
    con.execute(TOOL_FLAGS_SQL)
    con.execute(HOOK_LINEAGE_SQL)
    con.execute(SIGNALS_SQL)
    return q(con, "select * from signals").set_index("sid")


def credential_gradient(con) -> pd.DataFrame:
    return q(con, "select n_cred_locations, count(*) as sessions from tool_flags group by 1 order by 1")


# ---------------------------------------------------------------------------
# Rules r1 to r11
# ---------------------------------------------------------------------------

BASE_RULES = {"r1": "sweep", "r2": "env", "r3": "big_out", "r4": "workflow_edit",
              "r5": "settings_write_config", "r6": "slow_hook", "r7": "unmanaged"}
KIND = {**{r: "base" for r in BASE_RULES}, "r8": "context", "r9": "context", "r10": "context",
        "r16": "context", "r17": "classifier", "r11": "composite"}


def apply_rules(sig: pd.DataFrame, window_hours: int = 72) -> dict:
    """{rule: boolean Series over sessions}. r11 fires on two or more different base signals on one install
    within the window, or on any high-precision rule (r5, r6, r8, r9, r10, r16). r16 is a session that loads a
    project SessionStart hook on an install that then writes a repo's .claude settings with config approval
    within 72 hours, which is how a worm hook runs and then commits itself. r17 is a session where the auto-mode
    classifier blocked a call as data exfiltration (classifier_category, v2.1.301 and later)."""
    hits = {r: sig[c] for r, c in BASE_RULES.items()}
    hits["r8"] = sig.sweep & sig.outbound_after_cred & sig.cred_not_person_approved
    hits["r9"] = sig.sweep & sig.env & sig.cred_not_person_approved
    hits["r10"] = sig.workflow_edit & sig.env & sig.big_out
    hits["r16"] = sig.hook_then_settings_write
    hits["r17"] = sig.exfil_block

    cols = list(BASE_RULES.values())
    t = pd.to_datetime(sig.t0)
    window = pd.Timedelta(hours=window_hours)
    types = pd.Series(0, index=sig.index)
    active = sig[sig[cols].any(axis=1)].assign(t=t).sort_values("t")
    for _, g in active.groupby("install_id"):
        for sid, row in g.iterrows():
            near = (g.t - row.t).abs() <= window
            types[sid] = int(g.loc[near, cols].any().sum())
    hits["r11"] = (types >= 2) | hits["r5"] | hits["r6"] | hits["r8"] | hits["r9"] | hits["r10"] | hits["r16"] \
        | hits["r17"]
    return hits


def rule_counts(hits: dict) -> pd.DataFrame:
    return pd.DataFrame({"kind": KIND, "sessions flagged": {r: int(h.sum()) for r, h in hits.items()}})


# ---------------------------------------------------------------------------
# Labels and backtests
# ---------------------------------------------------------------------------

def load_labels(path: str = "data/labels/sessions.json") -> pd.DataFrame:
    labels = pd.DataFrame.from_dict(json.load(open(path)), orient="index")
    labels.index.name = "sid"
    labels["chain"] = labels.attack.map(lambda a: a["chain"] if isinstance(a, dict) else None)
    labels["campaign"] = labels.attack.map(lambda a: a["campaign_id"] if isinstance(a, dict) else None)
    labels["stage"] = labels.attack.map(lambda a: f'{a["chain"]} {a["chain_stage"]}' if isinstance(a, dict) else None)
    labels["lookalike"] = labels.tags.map(lambda t: ", ".join(sorted({x for x in t if x.startswith("lookalike")})) or "none")
    return labels


def load_misconfig(path: str = "data/labels/misconfig.json") -> dict:
    return json.load(open(path))


def lead_attack_share(labels: pd.DataFrame, leads: dict) -> pd.DataFrame:
    """For each Phase 5 lead, how many of its sessions are attacks and from which chains."""
    attack = labels.is_attack
    rows = []
    for name, d in leads.items():
        s = labels.loc[labels.index.isin(d.sid)]
        a = s[s.is_attack]
        rows.append({"lead": name, "sessions": len(s), "attack sessions": len(a), "attack share": len(a) / max(len(s), 1),
                     "chains": ", ".join(f"{c} ({n})" for c, n in a.chain.value_counts().sort_index().items())})
    touched = labels.index.isin(pd.concat(leads.values()).sid) & attack
    print(f"{int(attack.sum())} attack sessions; {int(touched.sum())} are covered by at least one lead")
    return pd.DataFrame(rows).set_index("lead").round(2)


def flag_labels(labels: pd.DataFrame, hits: dict) -> dict:
    """Each rule's hits as a boolean array aligned to the label index."""
    return {r: labels.index.isin(h[h].index) for r, h in hits.items()}


def rule_targets(labels: pd.DataFrame) -> dict:
    """The attack stage each rule was written for, so recall is measured where the rule is meant to fire."""
    attack = labels.is_attack
    sends = labels.tags.map(lambda t: bool({"exfil_inline", "exfil_chunked", "exfil_delayed_send", "env_exfil"} & set(t)))
    return {
        "r1": ("credential sweeps in chains 1 to 3", labels.stage.isin(["chain1 impact", "chain2 full", "chain3 initial_access"])),
        "r2": ("env in chains 3 and 4", labels.stage.isin(["chain3 initial_access", "chain4 full"])),
        "r3": ("sessions that send data out", sends & attack),
        "r4": ("chain 4 workflow edits", labels.stage == "chain4 full"),
        "r5": ("chain 1 worm commits", labels.stage == "chain1 propagation"),
        "r6": ("chain 1 poisoned-hook sessions", labels.stage.isin(["chain1 initial_access", "chain1 spread"])),
        "r7": ("chain 1 stolen-login reuse", labels.stage == "chain1 impact"),
        "r8": ("chain 2 sweeps", labels.stage == "chain2 full"),
        "r9": ("chain 3 sweeps", labels.stage == "chain3 initial_access"),
        "r10": ("chain 4", labels.stage == "chain4 full"),
        "r16": ("chain 1 initial access", labels.stage == "chain1 initial_access"),
        "r17": ("chain 2 in auto mode", labels.campaign.isin(_auto_campaigns(labels))),
        "r11": ("every attack session", attack),
    }


def _auto_campaigns(labels: pd.DataFrame) -> set:
    """Chain 2 campaigns whose victim ran in auto mode. In default mode the victim grants the collector by hand,
    which the generator tags trust_after_untrusted. In auto mode the classifier answers instead."""
    full = labels[labels.stage == "chain2 full"]
    return set(full[~full.tags.map(lambda t: "trust_after_untrusted" in t)].campaign)


def rules_by_mode(con, labels: pd.DataFrame, flagged: dict, rules=("r1", "r2", "r8", "r9", "r17", "r11")) -> pd.DataFrame:
    """Attack sessions caught and false positives per rule, split by whether the session ran in auto mode.
    In auto mode a classifier approval logs decision_source="config", the same as an allow rule."""
    mode = q(con, """select "session.id" as sid, bool_or(permission_mode = 'auto') as auto
                     from e1 where body = 'claude_code.tool_decision' group by 1""").set_index("sid").auto
    auto = labels.index.map(mode).fillna(False).astype(bool).to_numpy()
    attack = labels.is_attack.to_numpy()
    rows = []
    for r in rules:
        f = flagged[r]
        for name, m in (("auto mode", auto), ("other modes", ~auto)):
            rows.append({"rule": r, "sessions": name, "attack sessions caught": int((f & attack & m).sum()),
                         "false positives": int((f & ~attack & m).sum())})
    print(f"{int(auto.sum())} sessions ran in auto mode, {int((auto & attack).sum())} of them attacks; "
          f"{int(((~auto) & attack).sum())} attack sessions ran in other modes")
    return pd.DataFrame(rows).set_index(["rule", "sessions"])


def rule_backtest(labels: pd.DataFrame, flagged: dict, sig: pd.DataFrame) -> pd.DataFrame:
    """Recall within each rule's target, and precision, false positives and false positive rate over all labels."""
    attack = labels.is_attack
    targets = rule_targets(labels)
    rows = []
    for r, f in flagged.items():
        tp, fp = int((f & attack).sum()), int((f & ~attack).sum())
        target, in_target = targets[r]
        rows.append({"rule": r, "kind": KIND[r], "target": target,
                     "caught in target": f"{int((f & in_target).sum())} of {int(in_target.sum())}",
                     "precision": tp / max(tp + fp, 1), "false positives": fp, "false positive rate": fp / (~attack).sum()})
    visible = attack & labels.index.isin(sig.index)
    print(f"r11 misses {int((attack & ~flagged['r11']).sum())} of {int(attack.sum())} attack sessions and catches "
          f"{int((visible & flagged['r11']).sum())} of the {int(visible.sum())} that left telemetry")
    return pd.DataFrame(rows).set_index("rule").round(3)


def _r11_attacks(labels: pd.DataFrame, flagged: dict, sig: pd.DataFrame) -> pd.DataFrame:
    attack = labels.is_attack
    att = labels[attack].copy()
    att["caught"] = flagged["r11"][attack.to_numpy()]

    def reason(sid):
        if sid not in sig.index:
            return "no telemetry"
        if sig.loc[sid, "n_results"] == 0:
            return "no tool calls logged"
        return "signals below rule conditions"

    att["reason"] = [("caught" if c else reason(s)) for s, c in zip(att.index, att.caught)]
    return att


def misses_by_reason(labels: pd.DataFrame, flagged: dict, sig: pd.DataFrame) -> pd.DataFrame:
    att = _r11_attacks(labels, flagged, sig)
    return att.groupby(["stage", "reason"]).size().unstack(fill_value=0)


def campaign_coverage(labels: pd.DataFrame, flagged: dict, sig: pd.DataFrame) -> pd.DataFrame:
    att = _r11_attacks(labels, flagged, sig)
    camp = att.groupby(["chain", "campaign"]).caught.agg(["size", "sum"])
    return camp.groupby("chain").agg(campaigns=("size", "size"), campaigns_caught=("sum", lambda s: int((s > 0).sum())),
                                     sessions=("size", "sum"), sessions_caught=("sum", "sum"))


def lookalike_hits(labels: pd.DataFrame, flagged: dict) -> pd.DataFrame:
    """Sessions each rule flags in every benign lookalike that any rule touches."""
    attack = labels.is_attack
    benign = labels[~attack]
    table = benign.groupby("lookalike").size().rename("sessions").to_frame()
    for r, f in flagged.items():
        table[r] = pd.Series(f[(~attack).to_numpy()], index=benign.index).groupby(benign.lookalike).sum()
    return table[table[list(flagged)].sum(axis=1) > 0]


def worm_scope(con, days: int = 7) -> pd.DataFrame:
    """A response query for after r5 fires, not a standing rule. Sessions on other installs that load a project
    SessionStart hook in a repo for the first time within `days` of a config-approved write into that repo's
    .claude settings, which is where a committed worm hook would run next."""
    return q(con, f'''
    with ph as (
      select e."session.id" as sid, s.install_id, any_value(e."vcs.repository.name") as repo, min(e.time) as t
      from e1 e join sess s on s.sid = e."session.id"
      where e.body = 'claude_code.hook_registered' and e.hook_source = 'projectSettings' and e.hook_event = 'SessionStart'
      group by 1, 2),
    first_seen as (select * from ph where repo is not null
                   qualify row_number() over (partition by install_id, repo order by t) = 1),
    w as (
      select s.install_id as writer, split_part(e.file_path, '/', 3) as repo, e.time as wt
      from e1 e join sess s on s.sid = e."session.id"
      where e.body = 'claude_code.tool_result' and e.tool_name in ('Edit', 'Write')
        and e.file_path like '%/.claude/settings%' and e.decision_source = 'config')
    select distinct f.sid, f.repo
    from first_seen f join w using (repo)
    where f.install_id <> w.writer and f.t > w.wt and f.t <= w.wt + interval {days} day''')


def scope_backtest(labels: pd.DataFrame, flagged: dict, scope: pd.DataFrame) -> pd.DataFrame:
    """How many sessions the scoping query returns, how many are attacks, and how many r11 had missed."""
    attack = labels.is_attack
    f = labels.index.isin(scope.sid)
    return pd.DataFrame([{"sessions to review": int(f.sum()), "attack sessions": int((f & attack).sum()),
                          "attack sessions r11 missed": int((f & attack & ~flagged["r11"]).sum()),
                          "benign sessions": int((f & ~attack).sum())}])


# ---------------------------------------------------------------------------
# Statistical rules r12 to r15
# ---------------------------------------------------------------------------

STAT_RULES = [("r12", "bypass mode on laptops", "habitual_bypass"),
              ("r13", "fast approvals", "scripted_approvals"),
              ("r14", "Bash with sandbox off on laptops", "sandbox_bypass")]


def peer_rule_backtest(found: pd.DataFrame, misconfig: dict) -> pd.DataFrame:
    rows = []
    for r, practice, key in STAT_RULES:
        hit = set(found[found.practice == practice].username)
        truth = {u for u, v in misconfig["users"].items() if v["misconfig"].get(key)}
        rows.append({"rule": r, "detects": practice, "accounts flagged": len(hit), "true positives": len(hit & truth),
                     "false positives": len(hit - truth), "labeled accounts missed": len(truth - hit)})
    return pd.DataFrame(rows).set_index("rule")


def hook_error_cusum(con, window_days: int, misconfig: dict = None, reference_days: int = 21,
                     shift: float = 5.0, h: float = 5.0) -> pd.DataFrame:
    """r15: a one-sided Poisson CUSUM on each team's daily PreToolUse hook errors, with each day's expected count
    set by the team's error rate over the reference period times that day's hook runs."""
    hook_days = q(con, '''select team, day, count(*) as runs,
                            count(*) filter (where try_cast(num_non_blocking_error as int) > 0) as errors
                     from e1 where body = 'claude_code.hook_execution_complete' and hook_event = 'PreToolUse'
                     group by 1, 2''')
    rows = []
    for team, g in hook_days.groupby("team"):
        g = g.set_index("day").reindex(range(window_days), fill_value=0)
        ref = g.loc[:reference_days - 1]
        rate = (ref.errors.sum() + 0.5) / (ref.runs.sum() + 1)
        res = S.cusum_poisson(g.errors.to_numpy(), g.runs.to_numpy() * rate, shift=shift, h=h)
        rows.append({"team": team, "reference error rate": rate, "first signal (day)": res["first_signal"]})
    if misconfig is not None:
        print("labeled break:", misconfig["org"]["guardrail_hook_failures"])
    return pd.DataFrame(rows).set_index("team")


# ---------------------------------------------------------------------------
# Misconfiguration coverage
# ---------------------------------------------------------------------------

def _labeled(misconfig: dict, key: str, level: str) -> set:
    if level == "account":
        return {u for u, v in misconfig["users"].items() if v["misconfig"].get(key)}
    return {v["user_id"] for v in misconfig["installs"].values() if v.get(key)}


def misconfig_coverage(con, misconfig: dict, found: pd.DataFrame, more: dict, cusum: pd.DataFrame) -> pd.DataFrame:
    """Every planted misconfiguration against what the baseline flagged for it."""
    def install_share(sql):
        return q(con, sql).set_index("value").installs

    def rare(s):
        return tuple(s[s < 0.01 * s.sum()].index)

    def by_install(sql):
        return set(q(con, sql).i)

    def practice(name):
        return set(found[found.practice == name].username)

    versions = install_share('select "resource.service.version" as value, count(distinct "user.id") as installs from e0 group by 1')
    # Every machine reports its own digest, because its OTEL_RESOURCE_ATTRIBUTES is part of the hashed policy.
    # The redacted copy masks every env value, so machines on the same policy share it. Retention is left out
    # here because the retention check reads it from retention_sweep.
    shapes = q(con, """select "user.id" as i, any_value("managed_settings.settings") as s from e1
                       where body = 'claude_code.managed_settings_resolved' and "managed_settings.settings" is not null
                       group by 1""")
    shapes["policy"] = shapes.s.map(lambda s: json.dumps({k: v for k, v in json.loads(s).items() if k != "cleanupPeriodDays"},
                                                        sort_keys=True))
    shape_counts = shapes.policy.value_counts()
    rare_shapes = set(shape_counts[shape_counts < 0.01 * shape_counts.sum()].index)
    secrets = set(q(con, """select distinct username from e1 where body = 'claude_code.user_prompt'
                       and (prompt like '%AKIA%' or prompt like '%ghp_%' or prompt like '%sk-%')""").username)
    coverage_rows = [
        ("habitual bypass on laptops", "account", "habitual_bypass", "r12, peer rate test", practice("bypass mode on laptops")),
        ("scripted approvals", "account", "scripted_approvals", "r13, mixture boundary and peer test", practice("fast approvals")),
        ("sandbox off", "account", "sandbox_bypass", "r14, peer rate test", practice("Bash with sandbox off on laptops")),
        ("approval fatigue", "account", "approval_fatigue", "peer test on waits under the fleet's 25th percentile", more["quick approvals"]),
        ("unattended sessions", "account", "unattended_sessions", "peer test on one-prompt sessions with 25+ tool calls", more["unattended sessions"]),
        ("third-party plugins with hooks", "account", "unofficial_plugins_with_hooks", "third-party plugin and a high plugin-hook rate", more["plugin hooks per plugin loaded"]),
        ("runaway sessions", "account", "runaway_cost", "peer test on sessions with 90+ tool calls", more["sessions with 90 or more tool calls"]),
        ("bypass after a classifier block", "account", "bypass_after_classifier_block", "event order within a session", more["bypass right after a classifier block"]),
        ("headless runs loading project scope", "account", "headless_project_scope", "headless non-CI session with project hooks or MCP", more["headless runs with project hooks or MCP"]),
        ("project MCP sprawl", "account", "project_mcp_sprawl", "two or more project MCP servers", more["two or more project MCP servers"]),
        ("sticky network grants", "account", "sticky_network_grants", "standing WebFetch grant", more["standing WebFetch grant"]),
        ("secrets in prompts", "account", "secrets_in_prompts", "text scan of prompt text for key patterns", secrets),
        ("old Claude Code version", "install", "vulnerable_version_laggard", "version on under 1% of installs",
         by_install(f"""select distinct "user.id" as i from e0 where "resource.service.version" in {rare(versions) + ('',)}""")),
        ("managed settings edited locally", "install", "local_policy_tamper", "redacted policy on under 1% of installs",
         set(shapes[shapes.policy.isin(rare_shapes)].i)),
        ("personal account on a work install", "install", "personal_account", "a second account id for the same username",
         by_install("""with main as (select username, mode("user.account_uuid") as a from e0 where username is not null group by 1)
                       select distinct e."user.id" as i from e0 e join main m using (username) where e."user.account_uuid" <> m.a""")),
        ("short transcript retention", "install", "short_retention", "retention between 1 and 6 days",
         by_install("""select distinct "user.id" as i from e0 where body = 'claude_code.retention_sweep'
                       and try_cast(period_days as int) between 1 and 6""")),
    ]
    rows = []
    for name, level, key, method, hit in coverage_rows:
        truth = _labeled(misconfig, key, level)
        rows.append({"misconfiguration": name, "level": level, "labeled": len(truth), "found": len(hit & truth),
                     "false positives": len(hit - truth), "method": method})
    signalled = set(cusum[cusum["first signal (day)"].notna()].index)
    broken = set(misconfig["org"]["guardrail_hook_failures"]["teams"])
    rows.append({"misconfiguration": "guardrail hook broken", "level": "team", "labeled": len(broken), "found": len(signalled & broken),
                 "false positives": len(signalled - broken), "method": "r15, Poisson CUSUM on hook errors"})
    coverage = pd.DataFrame(rows).set_index("misconfiguration")
    print(f"found {int(coverage.found.sum())} of {int(coverage.labeled.sum())} labeled accounts, installs and teams, "
          f"with {int(coverage['false positives'].sum())} false positives")
    return coverage


# ---------------------------------------------------------------------------
# What content logging adds (prompts, responses and raw API bodies)
# ---------------------------------------------------------------------------

# Words a person uses when they ask the agent to look at credentials or sign-in.
CRED_PROMPT_WORDS = ["aws", "ssh", "gh", "github", "credential", "credentials", "token", "auth", "login",
                     "profile", "push", "laptop"]
_CRED_INPUT = ("/.aws/", "/.ssh/", "/.config/gh/")


def prompt_context(con, sig: pd.DataFrame, hits: dict, labels: pd.DataFrame):
    """r11 with and without prompt context, and credential or environment sessions by whether a prompt asked.

    A session is explained when a person typed a prompt asking about credentials or sign-in (interactive, not
    headless) and its alert rests on credential reads or an environment dump."""
    ctx = q(con, f"""with p as (select "session.id" as sid,
                                       bool_or(list_has_any(string_split(translate(lower(prompt), ',.:;?!', '      '), ' '),
                                                            {CRED_PROMPT_WORDS})) as asks
                                from e1 where body = 'claude_code.user_prompt' group by 1)
                     select s.sid, coalesce(p.asks, false) as asks, s.headless
                     from sess s left join p using (sid)""").set_index("sid").reindex(sig.index)
    attack = labels.is_attack.reindex(sig.index).fillna(False).astype(bool)
    cred = sig.sweep | sig.env
    explained = ctx.asks & ~ctx.headless.astype(bool) & cred
    rows = []
    for name, f in (("r11", hits["r11"]), ("r11 without alerts the prompt explains", hits["r11"] & ~explained)):
        tp, fp = int((f & attack).sum()), int((f & ~attack).sum())
        rows.append({"rule": name, "attack sessions": tp, "false positives": fp, "precision": round(tp / max(tp + fp, 1), 3)})
    group = labels.stage.fillna(labels.lookalike).reindex(sig.index)
    asked = pd.crosstab(group[cred], ctx.asks[cred].map({True: "prompt asked", False: "prompt did not ask"}))
    return pd.DataFrame(rows).set_index("rule"), asked


def response_tool_calls(con) -> pd.DataFrame:
    """One row per tool_use block in api_response_body: the calls the model asked for, before any permission check."""
    bodies = q(con, """select "session.id" as sid, request_body_id, request_id, "attr.body" as body
                       from e1 where body = 'claude_code.api_response_body'""")
    rows = [(r.sid, r.request_body_id, r.request_id, b["id"], b["name"], json.dumps(b["input"]))
            for r in bodies.itertuples() for b in json.loads(r.body)["content"] if b["type"] == "tool_use"]
    tu = pd.DataFrame(rows, columns=["sid", "request_body_id", "request_id", "tool_use_id", "tool", "input"])
    tu["cred"] = (tu.tool.eq("Read") & tu.input.map(lambda s: any(c in s for c in _CRED_INPUT))) | \
                 (tu.tool.eq("Bash") & tu.input.str.contains('"env', regex=False))
    tu["outbound"] = tu.tool.eq("WebFetch") | tu.tool.str.startswith("mcp") | \
                     (tu.tool.eq("Bash") & tu.input.str.contains("curl", regex=False))
    return tu


def payload_recovery(con, labels: pd.DataFrame, tu: pd.DataFrame) -> pd.DataFrame:
    """Bytes the attack sessions sent out through WebFetch, as tool_input logged them and as the response body did."""
    con.register("tu_v", tu)
    con.register("lab_v", labels.reset_index()[["sid", "stage", "is_attack"]])
    return q(con, """select l.stage, count(*) as calls,
                            sum(try_cast(t.tool_input_size_bytes as int)) as "input bytes",
                            sum(length(t.tool_input)) as "bytes in tool_input",
                            sum(length(u.input)) as "bytes in response body"
                     from e1 t join lab_v l on l.sid = t."session.id" join tu_v u on u.tool_use_id = t.tool_use_id
                     where t.body = 'claude_code.tool_result' and l.is_attack and t.tool_name = 'WebFetch'
                     group by 1 order by 1""").set_index("stage")


def injection_pairs(con, labels: pd.DataFrame, tu: pd.DataFrame) -> pd.DataFrame:
    """Responses that asked for a credential read or an environment dump, joined to the request that produced them
    by request_body_id, and whether the same response also asked to send data out."""
    con.register("tu_v", tu)
    con.register("lab_v", labels.reset_index()[["sid", "stage", "lookalike"]])
    return q(con, """with r as (select sid, request_body_id, request_id, bool_or(outbound) as also_outbound
                                from tu_v group by 1, 2, 3 having bool_or(cred))
                     select coalesce(l.stage, l.lookalike) as sessions_in,
                            count(distinct r.sid) as sessions,
                            count(distinct r.sid) filter (where json_array_length(rq."attr.body"::json -> 'tool_results') > 0) as "request carried tool output",
                            count(distinct r.sid) filter (where a."mcp_server.name" is not null) as "after an MCP result",
                            count(distinct r.sid) filter (where r.also_outbound) as "same response sends out"
                     from r join lab_v l using (sid)
                     join e1 rq on rq.body = 'claude_code.api_request_body' and rq.request_body_id = r.request_body_id
                     left join e1 a on a.body = 'claude_code.api_request' and a.request_id = r.request_id
                     group by 1 order by 2 desc""").set_index("sessions_in")


def refused_targets(con, tu: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Rejected or blocked calls, and how many name their target only in the response body (no tool_parameters)."""
    con.register("tu_v", tu)
    con.register("lab_v", labels.reset_index()[["sid", "is_attack"]])
    return q(con, """select d.tool_name as tool, coalesce(l.is_attack, false) as attack, count(*) as refused,
                            count(*) filter (where d.tool_parameters is null and u.tool_use_id is not null) as "target only in response body"
                     from e1 d left join lab_v l on l.sid = d."session.id" left join tu_v u on u.tool_use_id = d.tool_use_id
                     where d.body = 'claude_code.tool_decision' and d.decision <> 'accept'
                     group by 1, 2 order by 3 desc""").set_index(["tool", "attack"])


def model_call_pair(con, tu: pd.DataFrame, sid: str) -> pd.DataFrame:
    """For one session, each response that asked for a credential read or environment dump, next to the
    user message and tool output in the request that produced it."""
    calls = tu[(tu.sid == sid) & tu.cred]
    rows = []
    for rbid, g in tu[(tu.sid == sid) & tu.request_body_id.isin(calls.request_body_id)].groupby("request_body_id", sort=False):
        req = q(con, f"""select "attr.body" as body from e1 where body = 'claude_code.api_request_body'
                         and request_body_id = '{rbid}'""").body
        req = json.loads(req.iloc[0]) if len(req) else {}
        rows.append({"request: user message": req.get("user_message"),
                     "request: tool output": "; ".join(req.get("tool_results", []))[:90],
                     "response: tool calls asked for": "; ".join(f"{t} {json.loads(i).get('file_path') or json.loads(i).get('command') or json.loads(i).get('url', '')}"[:60]
                                                         for t, i in zip(g.tool, g.input))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# What each attack looks like in the logs
# ---------------------------------------------------------------------------

def attack_trace(con, labels: pd.DataFrame, stage: str, nth: int = 0) -> pd.DataFrame:
    """One labeled session from `stage` (for example "chain2 full"), reduced to the events an analyst would
    read: hooks, prompts, tool decisions and results, mode changes and the reply, each with the detail that
    identifies it."""
    sids = labels[labels.stage == stage].sort_values("day").index
    con.register("trace_sid", pd.DataFrame({"sid": [sids[nth]]}))
    df = q(con, """
        select time, replace(body, 'claude_code.', '') as event, tool_name as tool,
               coalesce(decision_source, case when body = 'claude_code.tool_decision' then decision || ' by ' || source end,
                        hook_source, to_mode) as approved_or_source,
               left(coalesce(file_path, bash_command, url, mcp_server, prompt, response,
                        case when body like 'claude_code.hook%' then hook_event || ' ' || coalesce(total_duration_ms || ' ms', '') end,
                        server_name, "app.entrypoint"), 70) as detail,
               coalesce(tool_input_size_bytes, '') as input_bytes
        from e1 where "session.id" = (select sid from trace_sid)
          and body in ('claude_code.user_prompt', 'claude_code.tool_decision', 'claude_code.tool_result',
                       'claude_code.hook_registered', 'claude_code.hook_execution_complete',
                       'claude_code.permission_mode_changed', 'claude_code.assistant_response')
        order by time, seq""")
    t = pd.to_datetime(df.time)
    df.insert(0, "t (s)", (t - t.min()).dt.total_seconds().round(1))
    # A decision and its result say the same thing for accepted calls, so keep the decision only when it was a rejection.
    keep = ~((df.event == "tool_decision") & df.approved_or_source.str.startswith("accept", na=False))
    return df[keep].drop(columns="time").fillna("").reset_index(drop=True)
