"""Baseline helpers for claude_otel_baseline.ipynb, Phases 1 to 5 and the Phase 7 hook health table.

Each function takes the DuckDB connection built by `connect()` (plus earlier results where a phase
builds on them) and returns a DataFrame or a value for the notebook to show. Charts stay in the
notebook. Nothing here reads label files. The label-based backtests are in `rules.py`.
"""

import warnings
from datetime import date

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import cohorts as C
from . import stats as S
from . import views as F
from .report import shape_table  # noqa: F401  (re-exported for the notebook)

WINDOW_START = date(2026, 7, 20)
CREDENTIAL_DIRS = ("~/.ssh", "~/.aws", "~/.config/gh")


def q(con, sql: str) -> pd.DataFrame:
    return con.execute(sql).df()


def set_display_options() -> None:
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 70)
    pd.set_option("display.max_rows", 60)


def connect(window_days: int = None, data_dir: str = "data/normalized", window_start: date = None):
    """Views p0 (default settings) and p1 (fleet settings) over the normalized tables, plus the feature views
    from `views.build_views`.

    With your own telemetry (see `otelbaseline.load`) there is no default-settings copy, so p0 reads the same
    table as p1, and the window starts on the first day in the data unless `window_start` is given."""
    con = duckdb.connect()
    con.execute("set TimeZone = 'UTC'")
    p1 = Path(data_dir) / "P1.parquet"
    p0 = Path(data_dir) / "P0.parquet"
    con.execute(f"create view p1 as select * from '{p1}'")
    con.execute(f"create view p0 as select * from '{p0 if p0.exists() else p1}'")
    synthetic = (Path(data_dir).parent / "labels" / "sessions.json").exists()
    if window_start is None:
        window_start = WINDOW_START if synthetic else con.execute("select min(time)::date from p1").fetchone()[0]
    if window_days is None:
        window_days = 61 if synthetic else int(con.execute(
            f"select datediff('day', date '{window_start}', max(time)::date) + 1 from p1").fetchone()[0])
    F.build_views(con, window_start, window_days)
    return con


# ---------------------------------------------------------------------------
# Phase 1: Load and profile
# ---------------------------------------------------------------------------

def profile_overview(con) -> pd.DataFrame:
    return q(con, '''select count(*) as sessions, count(distinct username) as accounts, count(distinct install_id) as installs,
                     count(*) filter (where headless) as headless_sessions,
                     count(*) filter (where username is null) as sessions_without_username
              from sess''')


EXPECTED_FIELDS = {
    "tool_result": ["tool_name", "success", "tool_input_size_bytes", "tool_result_size_bytes", "decision_source"],
    "tool_decision": ["tool_name", "decision", "source"],
    "api_request": ["model", "cost_usd", "duration_ms"],
    "hook_registered": ["hook_event", "hook_source"],
    "mcp_server_connection": ["server_name", "server_scope", "status"],
}


def field_completeness(con, expected: dict = EXPECTED_FIELDS) -> pd.DataFrame:
    """Share of each event's rows where a field the later phases use is missing."""
    rows = []
    for event, fields in expected.items():
        for f in fields:
            r = q(con, f'''select count(*) as n, avg(case when "{f}" is null then 1.0 else 0.0 end) as missing
                           from e1 where body = 'claude_code.{event}' ''')
            rows.append({"event": event, "field": f, "rows": int(r.n[0]), "missing share": round(float(r.missing[0]), 3)})
    return pd.DataFrame(rows)


def logging_coverage(con) -> pd.DataFrame:
    """What the fleet settings add over the defaults: tool input, tool parameters, prompt text and raw request bodies."""
    coverage = []
    settings = {"p0": "default", "p1": "fleet, every setting on"}
    for name, label in settings.items():
        coverage.append(q(con, f'''select '{label}' as logging,
            avg(case when tool_input is not null then 1.0 else 0.0 end) filter (where body = 'claude_code.tool_result') as tool_input_share,
            avg(case when tool_parameters is not null then 1.0 else 0.0 end) filter (where body = 'claude_code.tool_result') as tool_parameters_share,
            avg(case when prompt <> '<REDACTED>' then 1.0 else 0.0 end) filter (where body = 'claude_code.user_prompt') as prompt_text_share,
            count(*) filter (where body = 'claude_code.assistant_response' and response <> '<REDACTED>') as response_texts,
            count(*) filter (where body = 'claude_code.api_request_body') as raw_request_bodies
          from {name}'''))
    return pd.concat(coverage).set_index("logging").round(3)


def sessions_by_day_and_hour(con):
    """Sessions per day, and the share of interactive and headless sessions starting in each UTC hour."""
    daily = q(con, "select day, count(*) as sessions from sess group by 1 order by 1").set_index("day").sessions
    hourly = q(con, '''select hour(t0) as hour, headless, count(*) as sessions from sess group by 1, 2''').pivot(
        index="hour", columns="headless", values="sessions").fillna(0)
    return daily, hourly / hourly.sum()


def volume_by_day_type(con) -> pd.DataFrame:
    return q(con, '''select case when dayofweek(t0) in (0, 6) then 'weekend' else 'weekday' end as day_type,
                     count(distinct day) as days, count(*) as sessions,
                     round(count(*) * 1.0 / count(distinct day), 1) as sessions_per_day
              from sess group by 1 order by 1''')


# Phase 1, exploring the events: what each event family records, the fields later phases rely on,
# one session read in order, and the keys that join events to each other.

EVENT_GROUP = {
    "tool_decision": "tool", "tool_result": "tool",
    "user_prompt": "content", "assistant_response": "content",
    "api_request_body": "content", "api_response_body": "content",
    "api_request": "model call", "api_error": "model call", "api_refusal": "model call",
    "api_retries_exhausted": "model call", "compaction": "model call",
    "hook_registered": "lifecycle", "hook_execution_start": "lifecycle", "hook_execution_complete": "lifecycle",
    "mcp_server_connection": "lifecycle", "plugin_loaded": "lifecycle", "plugin_installed": "lifecycle",
    "skill_activated": "lifecycle", "subagent_completed": "lifecycle", "permission_mode_changed": "lifecycle",
    "at_mention": "lifecycle", "auth": "lifecycle",
    "managed_settings_resolved": "configuration", "retention_sweep": "configuration",
}


def event_inventory(con) -> pd.DataFrame:
    """Rows, sessions and installs per event, with the share of sessions that emit it."""
    df = q(con, """select replace(body, 'claude_code.', '') as event, count(*) as rows,
                          count(distinct "session.id") as sessions, count(distinct "user.id") as installs
                   from e1 group by 1""")
    total = q(con, "select count(*) as n from sess").n[0]
    df["share of sessions"] = (df.sessions / total).round(3)
    df.insert(0, "group", df.event.map(EVENT_GROUP).fillna("other"))
    return df.sort_values(["group", "rows"], ascending=[True, False]).set_index(["group", "event"])


# (group, event, field, kind, what it answers). kind: cat = list top values, text = show one example, num = median.
FIELD_GUIDE = [
    ("tool", "tool_result", "tool_input", "text", "what the tool was pointed at: file path, URL, search pattern"),
    ("tool", "tool_result", "tool_parameters", "text", "Bash command and sandbox flag, MCP server and tool"),
    ("tool", "tool_result", "tool_input_size_bytes", "num", "input size, kept when tool_input is cut"),
    ("tool", "tool_result", "decision_source", "cat", "who allowed the call that ran"),
    ("tool", "tool_result", "error_type", "cat", "failure category, logged without tool details"),
    ("tool", "tool_result", "error", "text", "full failure message, needs tool details"),
    ("tool", "tool_decision", "decision", "cat", "accepted or rejected"),
    ("tool", "tool_decision", "source", "cat", "who decided: config, a person, a hook"),
    ("tool", "tool_decision", "classifier_verdict", "cat", "separates auto mode decisions from allow rules"),
    ("tool", "tool_decision", "permission_mode", "cat", "mode the session was in at the decision"),
    ("tool", "tool_decision", "classifier_category", "cat", "rule a classifier block named, needs tool details"),
    ("lifecycle", "hook_registered", "hook_source", "cat", "where a hook was defined, repo or user or policy"),
    ("lifecycle", "hook_execution_complete", "hook_source", "cat", "only policySettings or merged on runs"),
    ("lifecycle", "hook_execution_complete", "total_duration_ms", "num", "how long the matching hooks ran"),
    ("lifecycle", "hook_execution_complete", "num_non_blocking_error", "cat", "hook errors that let the call continue"),
    ("lifecycle", "mcp_server_connection", "server_scope", "cat", "user, project or plugin scope"),
    ("lifecycle", "plugin_loaded", "marketplace.name", "cat", "where a plugin came from"),
    ("lifecycle", "permission_mode_changed", "to_mode", "cat", "mode switches, including into bypass"),
    ("lifecycle", "tool_result", "agent_id", "text", "which subagent ran the call, absent on the main session"),
    ("configuration", "managed_settings_resolved", "managed_settings.settings", "text", "setting names and numbers, other strings masked"),
    ("configuration", "managed_settings_resolved", "managed_settings.resolved_sha256", "text", "digest of the machine's own policy before redaction"),
    ("configuration", "retention_sweep", "period_days", "cat", "local transcript retention in days"),
    ("configuration", "tool_result", "app.version", "cat", "Claude Code version, needs OTEL_METRICS_INCLUDE_VERSION"),
    ("configuration", "tool_result", "app.entrypoint", "cat", "terminal, SDK or IDE session"),
    ("configuration", "tool_result", "runtime", "cat", "custom attribute from OTEL_RESOURCE_ATTRIBUTES"),
    ("configuration", "tool_result", "host.name", "text", "machine name written per install, the join to endpoint logs"),
    ("configuration", "tool_result", "anthropic.custom_base_url", "cat", "true when ANTHROPIC_BASE_URL points away from Anthropic"),
    ("content", "user_prompt", "prompt", "text", "what the person asked for"),
    ("content", "assistant_response", "response", "text", "what the model answered"),
    ("content", "api_response_body", "attr.body", "text", "tool calls the model asked for, before any check"),
]


def field_guide(con) -> pd.DataFrame:
    """For each field in FIELD_GUIDE, the share of that event's rows where it is filled, its distinct values and
    a short sample: the top values for categories, one example for text, the median for numbers."""
    rows = []
    for group, event, field, kind, why in FIELD_GUIDE:
        col = f'"{field}"'
        base = f"from e1 where body = 'claude_code.{event}'"
        filled = f"{col} is not null and {col}::varchar <> '<REDACTED>'"
        r = q(con, f"select count(*) as n, count(*) filter (where {filled}) as f, count(distinct {col}) as d {base}")
        if kind == "cat":
            top = q(con, f"select {col}::varchar as v, count(*) as c {base} and {filled} group by 1 order by 2 desc, 1 limit 3")
            sample = ", ".join(str(v)[:20] for v in top.v)
        elif kind == "num":
            sample = f"median {q(con, f'select median(try_cast({col} as double)) as m {base}').m[0]:,.0f}"
        else:
            ex = q(con, f"select {col}::varchar as v, count(*) as c {base} and {filled} group by 1 order by 2 desc, 1 limit 1")
            sample = ex.v[0][:60] if len(ex) else ""
        rows.append({"group": group, "event": event, "field": field,
                     "filled": round(int(r.f[0]) / max(int(r.n[0]), 1), 3), "distinct": int(r.d[0]),
                     "sample": sample, "answers": why})
    return pd.DataFrame(rows).set_index(["group", "event", "field"])


def walkthrough_session(con) -> str:
    """A short interactive session on the newest version, with a classifier decision, a hook run, an MCP connection
    and a Bash call, so every join key in `join_keys` is present."""
    return q(con, """select s.sid from sess s join e1 e on e."session.id" = s.sid
                     where s.username is not null and not s.headless and e."app.version" = '2.1.314'
                     group by s.sid, s.t0
                     having count(*) between 25 and 45
                        and bool_or(e.classifier_verdict is not null)
                        and bool_or(e.body = 'claude_code.hook_execution_complete')
                        and bool_or(e.body = 'claude_code.mcp_server_connection')
                        and bool_or(e.body = 'claude_code.tool_result' and e.tool_name = 'Bash')
                     order by s.t0, s.sid limit 1""").sid[0]


def session_timeline(con, sid: str) -> pd.DataFrame:
    """One session's events in order, with the join keys shortened and one detail per event."""
    df = q(con, f"""select time, replace(body, 'claude_code.', '') as event, tool_name, decision, source, classifier_verdict,
                           right(tool_use_id, 6) as tool_use, right(request_id, 6) as request, left(request_body_id, 6) as body_pair,
                           coalesce(hook_source, server_scope, to_mode, decision_source) as context,
                           left(coalesce(json_extract_string(tool_input, '$.file_path'), json_extract_string(tool_input, '$.command'),
                                         json_extract_string(tool_input, '$.url'), json_extract_string(tool_input, '$.pattern'),
                                         prompt, response, hook_event, server_name, "plugin.name",
                                         'retention ' || period_days || ' days',
                                         left("managed_settings.resolved_sha256", 12)), 48) as detail
                    from e1 where "session.id" = '{sid}' order by time, seq""")
    t = pd.to_datetime(df.time)
    df.insert(0, "t (s)", (t - t.min()).dt.total_seconds().round(1))
    return df.drop(columns="time").fillna("")


def join_keys(con) -> pd.DataFrame:
    """How often each key joins one event to another across the window."""
    checks = [
        ("tool_use_id", "tool_result to its tool_decision",
         """select avg(case when d.tool_use_id is not null then 1.0 else 0 end) as share, count(*) as n
            from e1 r left join (select distinct tool_use_id from e1 where body = 'claude_code.tool_decision') d using (tool_use_id)
            where r.body = 'claude_code.tool_result'"""),
        ("request_id", "tool_decision to the api_request that asked for it",
         """select avg(case when a.request_id is not null then 1.0 else 0 end) as share, count(*) as n
            from e1 d left join (select distinct request_id from e1 where body = 'claude_code.api_request') a using (request_id)
            where d.body = 'claude_code.tool_decision'"""),
        ("request_body_id", "api_response_body to its api_request_body",
         """select avg(case when b.request_body_id is not null then 1.0 else 0 end) as share, count(*) as n
            from e1 r left join (select distinct request_body_id from e1 where body = 'claude_code.api_request_body') b using (request_body_id)
            where r.body = 'claude_code.api_response_body'"""),
        ("prompt.id", "tool_result to the user_prompt of its turn",
         """select avg(case when p."prompt.id" is not null then 1.0 else 0 end) as share, count(*) as n
            from e1 r left join (select distinct "prompt.id" from e1 where body = 'claude_code.user_prompt') p using ("prompt.id")
            where r.body = 'claude_code.tool_result'"""),
        ("session.id and hook_event", "hook run back to a single registered source",
         """select avg(case when g.n_src = 1 then 1.0 else 0 end) as share, count(*) as n
            from e1 x left join (select "session.id" as sid, hook_event, count(distinct hook_source) as n_src
                                 from e1 where body = 'claude_code.hook_registered' group by 1, 2) g
              on g.sid = x."session.id" and g.hook_event = x.hook_event
            where x.body = 'claude_code.hook_execution_complete'"""),
    ]
    rows = []
    for key, joins, sql in checks:
        r = q(con, sql)
        rows.append({"key": key, "joins": joins, "rows": int(r.n[0]), "share joined": round(float(r.share[0]), 3)})
    return pd.DataFrame(rows).set_index("key")


# ---------------------------------------------------------------------------
# Phase 2: Summary statistics
# ---------------------------------------------------------------------------

def _attributed_sessions(con) -> pd.DataFrame:
    return q(con, "select * from sess where username is not null")


def per_account_summary(con) -> pd.DataFrame:
    sessions = _attributed_sessions(con)
    per_account = sessions.groupby("username").agg(sessions=("sid", "count"), results=("n_results", "median"),
                                                   cost=("cost_usd", "median"), minutes=("duration_s", lambda s: s.median() / 60))
    return per_account.describe(percentiles=[.1, .5, .9, .99]).round(2)


def runtime_summary(con) -> pd.DataFrame:
    sessions = _attributed_sessions(con)
    return sessions.groupby(["runtime", "headless"]).agg(sessions=("sid", "count"), accounts=("username", "nunique"),
                                                         results=("n_results", "median"), prompts=("n_prompts", "median")).round(1)


def approval_mix(con) -> pd.DataFrame:
    """Who approved each tool result, by runtime. A classifier approval reports decision_source = 'config'
    on the result, so the verdict comes from the matching tool_decision."""
    mix = q(con, '''select r.runtime,
                      case when d.classifier_verdict = 'allow' then 'classifier' else r.decision_source end as approved_by,
                      count(*) as n
               from e1 r left join e1 d on d.body = 'claude_code.tool_decision' and d.tool_use_id = r.tool_use_id
               where r.body = 'claude_code.tool_result' group by 1, 2''')
    mix = mix.pivot(index="runtime", columns="approved_by", values="n").fillna(0)
    return mix.div(mix.sum(axis=1), axis=0).round(3)


def posture_by_runtime(con) -> pd.DataFrame:
    posture = q(con, '''select runtime, count(*) as sessions,
                          avg(case when n_bypass_change > 0 then 1.0 else 0.0 end) as bypass_session_share
                   from sess where runtime is not null group by 1 order by 1''').set_index("runtime")
    posture["sandbox_off_bash_share"] = q(con, '''select runtime, avg(case when sandbox_off then 1.0 else 0.0 end) as share
        from e1 where body = 'claude_code.tool_result' and tool_name = 'Bash' group by 1''').set_index("runtime").share
    return posture.round(3)


# ---------------------------------------------------------------------------
# Phase 3: Frequency
# ---------------------------------------------------------------------------

def tool_frequency(con) -> pd.DataFrame:
    """Tool results per tool with share and cumulative share, and prints the Gini coefficient across tools."""
    tools = q(con, '''select case when tool_name like 'mcp%' then 'mcp:' || split_part(tool_name, '__', 2) else tool_name end as tool,
                        count(*) as calls, count(distinct username) as accounts, count(distinct "session.id") as sessions,
                        min(day) as first_day
                 from e1 where body = 'claude_code.tool_result' group by 1 order by calls desc, tool''')
    tools["share"] = (tools.calls / tools.calls.sum()).round(5)
    tools["cumulative"] = tools.share.cumsum().round(3)
    print("Gini of calls across tools", round(S.gini(tools.calls.to_numpy()), 3))
    return tools


def mcp_servers_by_scope(con) -> pd.DataFrame:
    mcp = q(con, '''with calls as (
                 select split_part(tool_name, '__', 2) as server, count(*) as calls, count(distinct username) as accounts,
                        min(day) as first_day
                 from e1 where body = 'claude_code.tool_result' and tool_name like 'mcp%' group by 1),
               conn as (
                 select server_name as server, mode(server_scope) as scope
                 from e1 where body = 'claude_code.mcp_server_connection' group by 1)
               select * from calls left join conn using (server) order by accounts desc, calls desc''')
    return mcp.groupby("scope").agg(servers=("server", "count"), accounts_per_server_max=("accounts", "max"),
                                    calls_min=("calls", "min"), calls_max=("calls", "max"))


def command_frequency(con) -> pd.DataFrame:
    cmds = q(con, '''select argv0, count(*) as calls, count(distinct username) as accounts, count(distinct "session.id") as sessions,
                       min(day) as first_day
                from e1 where body = 'claude_code.tool_result' and tool_name = 'Bash' and argv0 <> '' group by 1
                order by calls desc, argv0''')
    cmds["share"] = (cmds.calls / cmds.calls.sum()).round(5)
    return cmds


def webfetch_destinations(con) -> pd.DataFrame:
    return q(con, '''select split_part(split_part(url, '//', 2), '/', 1) as destination, count(*) as calls,
                     count(distinct "session.id") as sessions, count(distinct username) as accounts, min(day) as first_day,
                     median(try_cast(tool_input_size_bytes as bigint)) as median_input_bytes
              from e1 where body = 'claude_code.tool_result' and tool_name = 'WebFetch'
              group by 1 order by calls desc, destination''')


# Where an account keeps its code. The synthetic fleet uses /Users/<username>/code/, so change this for yours.
CODE_DIR = "'/Users/' || username || '/code/%'"
PLACE = '''case when file_path like ''' + CODE_DIR + ''' then 'own code directory'
                when file_path like '~/%' then 'home directory'
                else 'other location' end'''


def file_locations(con) -> pd.DataFrame:
    return q(con, f'''select {PLACE} as location, tool_name, count(*) as calls, count(distinct "session.id") as sessions,
                        count(distinct username) as accounts
                 from e1 where body = 'claude_code.tool_result' and file_path is not null and username is not null
                 group by 1, 2 order by 1, 2''')


def files_outside_code_dir(con) -> pd.DataFrame:
    return q(con, f'''select array_to_string(list_slice(string_split(file_path, '/'), 1, -2), '/') as directory, tool_name,
                          count(*) as calls, count(distinct "session.id") as sessions, count(distinct username) as accounts,
                          count(*) filter (where decision_source = 'config') as approved_by_config,
                          count(*) filter (where decision_source = 'user_temporary') as approved_by_person
                   from e1 where body = 'claude_code.tool_result' and file_path is not null and username is not null
                     and {PLACE} <> 'own code directory'
                   group by 1, 2 order by calls desc, directory, tool_name''')


def credential_read_outcomes(con) -> pd.DataFrame:
    return q(con, '''select case when file_path like '%/.ssh/%' then '~/.ssh' when file_path like '%/.aws/%' then '~/.aws' else '~/.config/gh' end as directory,
                     count(*) as reads, count(*) filter (where success = 'true') as returned,
                     count(*) filter (where error_type = 'Error:ENOENT') as file_not_found,
                     median(try_cast(tool_result_size_bytes as bigint)) filter (where success = 'true') as median_bytes_returned
              from e1 where body = 'claude_code.tool_result'
                and (file_path like '%/.ssh/%' or file_path like '%/.aws/%' or file_path like '%/.config/gh/%')
              group by 1 order by 2 desc''')


def rarest_values(con, n: int = 20) -> pd.DataFrame:
    """The rarest values across tools, commands, hooks, MCP connections, plugins, permission modes and sandbox,
    each ranked by its share of its own feature."""
    rare = q(con, '''
    with feats as (
      select 'tool' as feature, case when tool_name like 'mcp%' then 'mcp:' || split_part(tool_name, '__', 2) else tool_name end as value,
             username, "session.id" as sid from e1 where body = 'claude_code.tool_result'
      union all select 'command', argv0, username, "session.id" from e1 where body = 'claude_code.tool_result' and tool_name = 'Bash' and argv0 <> ''
      union all select 'hook', hook_source || ' ' || hook_event, username, "session.id" from e1 where body = 'claude_code.hook_registered'
      union all select 'mcp connection', server_scope || ' ' || status, username, "session.id" from e1 where body = 'claude_code.mcp_server_connection'
      union all select 'plugin', coalesce("plugin.scope", '') || ' ' || coalesce("plugin.name", ''), username, "session.id" from e1 where body = 'claude_code.plugin_loaded'
      union all select 'permission mode', to_mode || ' via ' || trigger, username, "session.id" from e1 where body = 'claude_code.permission_mode_changed'
      union all select 'sandbox', 'sandbox off', username, "session.id" from e1 where body = 'claude_code.tool_result' and sandbox_off
    )
    select feature, value, count(*) as events, count(distinct sid) as sessions, count(distinct username) as accounts
    from feats group by 1, 2''')
    rare["share of feature"] = rare.events / rare.groupby("feature").events.transform("sum")
    rare = rare.sort_values(["share of feature", "feature", "value"]).reset_index(drop=True)
    return rare.head(n).round({"share of feature": 5})


# (expression, filter, view). The settings digest needs OTEL_LOG_MANAGED_SETTINGS=1, which the
# default profile leaves off, so that field reads the fleet profile (e1).
CONFIG_FIELDS = {
    "Claude Code version": ('"resource.service.version"', "true", "e0"),
    "managed settings, redacted": ('left(md5("managed_settings.settings"), 12)', "body = 'claude_code.managed_settings_resolved'", "e1"),
    "transcript retention (days)": ("cast(period_days as varchar)", "body = 'claude_code.retention_sweep'", "e0"),
    "plugin marketplace": ('"marketplace.name"', "body = 'claude_code.plugin_loaded'", "e0"),
}


def configuration_values(con) -> pd.DataFrame:
    """Installs and accounts per value of each configuration field, and prints how many accounts use two account ids."""
    config = pd.concat([q(con, f"""select '{label}' as field, {expr} as value, count(distinct "user.id") as installs,
                                 count(distinct username) as accounts
                          from {view} where {where} group by 2""") for label, (expr, where, view) in CONFIG_FIELDS.items()])
    ids = q(con, 'select username, count(distinct "user.account_uuid") as account_ids from e0 where username is not null group by 1')
    print(f"accounts signed in under more than one account id: {int((ids.account_ids > 1).sum())}")
    return config.sort_values(["field", "installs", "value"]).set_index(["field", "value"])


# ---------------------------------------------------------------------------
# Phase 4: Distribution
# ---------------------------------------------------------------------------

def session_frame(con) -> pd.DataFrame:
    """Attributed sessions with at least one tool result, with person-approved and config-approved shares."""
    sf = q(con, "select * from sess where username is not null and n_results > 0")
    sf["prompted_share"] = sf.n_prompted / sf.n_results
    sf["config_share"] = sf.n_config / sf.n_results
    return sf


def approval_waits(con) -> pd.DataFrame:
    return q(con, "select gap_s from dgap where source = 'user_temporary'")


def outbound_inputs(con) -> pd.DataFrame:
    outbound = q(con, '''select case when tool_name like 'mcp%' then 'MCP tools' else tool_name end as tool_class,
                            try_cast(tool_input_size_bytes as double) as bytes
                     from e1 where body = 'claude_code.tool_result' and (tool_name = 'WebFetch' or tool_name like 'mcp%')''')
    return outbound[outbound.bytes > 0]


def session_start_hooks(con) -> pd.DataFrame:
    return q(con, '''select try_cast(total_duration_ms as double) as dur, try_cast(additional_context_chars as double) as ctx
                     from e1 where body = 'claude_code.hook_execution_complete' and hook_event = 'SessionStart' ''')


def tail_cutoffs(con, sf: pd.DataFrame, waits: pd.DataFrame, outbound: pd.DataFrame) -> pd.DataFrame:
    """A generalized Pareto fit to each feature's top 10%, with cutoffs at 1% and 0.25%. When the fit cannot be
    trusted, a robust cutoff on the log scale (median plus 3.5 robust scales) instead."""
    hooks = session_start_hooks(con)
    features = {
        "session duration (s)": sf.duration_s, "approval wait (s)": waits.gap_s, "hook runtime (ms)": hooks.dur,
        "hook injected context (chars)": hooks.ctx, "tool results per session": sf.n_results.astype(float),
        "WebFetch input (bytes)": outbound[outbound.tool_class == "WebFetch"].bytes,
        "MCP input (bytes)": outbound[outbound.tool_class == "MCP tools"].bytes,
    }
    rows = []
    for name, x in features.items():
        x = x.dropna().to_numpy(dtype=float)
        x = x[x > 0]
        fit = S.fit_gpd_tail(x, 0.9)
        row = {"feature": name, "n": len(x), "GPD fit trusted": fit["ok"], "reason": fit["reason"] or ""}
        if fit["ok"]:
            for pct in (0.01, 0.0025):
                t = S.gpd_quantile(fit, pct)
                row[f"cutoff at {pct:.2%}"] = round(t, 0)
                row[f"above at {pct:.2%}"] = int((x > t).sum())
        else:
            c, s_, _ = S.robust_scale(np.log1p(x))
            t = float(np.expm1(c + 3.5 * s_))
            row["cutoff (robust, log)"] = round(t, 0)
            row["above (robust, log)"] = int((x > t).sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("feature").fillna("")


# ---------------------------------------------------------------------------
# Phase 5: Grouping
# ---------------------------------------------------------------------------

def build_cohorts(con, sf: pd.DataFrame):
    """Account profiles, the silhouette sweep and the chosen k. Adds the cohort to `sf` in place."""
    profiles = C.account_profiles(con)
    sweep = C.sweep(C.standardize(profiles))
    k = C.choose_k(sweep)
    profiles["cohort"] = pd.Series(C.assign(profiles, k))
    sf["cohort"] = sf.username.map(profiles.cohort)
    return profiles, sweep, k


def sweep_table(sweep: pd.DataFrame) -> pd.DataFrame:
    return sweep.round(3).set_index("k").T


def cohort_variance(sf: pd.DataFrame, k: int) -> pd.DataFrame:
    """Intraclass correlation of each feature between accounts and between cohorts."""
    icc = []
    for label, col in [("log session duration", "duration_s"), ("log tool results", "n_results"), ("log cost", "cost_usd")]:
        x = np.log1p(sf[col])
        icc.append({"feature": label, "between accounts": S.icc1(x, sf.username), f"between {k} cohorts": S.icc1(x, sf.cohort)})
    for label, col in [("person-approved share of results", "prompted_share"), ("config-approved share of results", "config_share")]:
        icc.append({"feature": label, "between accounts": S.icc1(sf[col], sf.username), f"between {k} cohorts": S.icc1(sf[col], sf.cohort)})
    return pd.DataFrame(icc).set_index("feature").round(3)


def cohort_table(profiles: pd.DataFrame) -> pd.DataFrame:
    return profiles.groupby("cohort").agg(
        accounts=("n_sessions", "size"), sessions_median=("n_sessions", "median"), headless=("headless_share", "median"),
        bash=("bash_share", "median"), read=("read_share", "median"), edit=("edit_share", "median"), mcp=("mcp_share", "median"),
        teams=("team", lambda s: ", ".join(sorted(set(s))))).round(2)


def fast_approval_boundary(con) -> float:
    """The fast-approval boundary from the shape of the waits. A Gaussian mixture on log wait, with the number of
    components chosen by BIC, and the cut where the fastest component stops being the most likely one."""
    from sklearn.mixture import GaussianMixture

    log_wait = np.log(approval_waits(con).gap_s.to_numpy()).reshape(-1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fits = {n: GaussianMixture(n, random_state=0, n_init=3).fit(log_wait) for n in (1, 2, 3, 4)}
    gm = fits[min(fits, key=lambda n: fits[n].bic(log_wait))]
    fast, nxt = np.argsort(gm.means_.ravel())[:2]
    grid = np.linspace(gm.means_.ravel()[fast], gm.means_.ravel()[nxt], 2000).reshape(-1, 1)
    fast_cut = float(np.exp(grid[np.argmax(gm.predict_proba(grid)[:, fast] < 0.5)][0]))
    print(f"{gm.n_components} components by BIC, fastest centred at {np.exp(gm.means_.ravel()[fast]):.2f} s "
          f"with {gm.weights_[fast]:.1%} of waits, boundary {fast_cut:.2f} s")
    return fast_cut


PEER_TESTS = {"bypass mode on laptops": ("bypass", "n"), "fast approvals": ("fast", "waits"),
              "Bash with sandbox off on laptops": ("sandbox_off", "calls")}


def posture_peer_tests(con, profiles: pd.DataFrame, fast_cut: float, rate_floor: float = 0.05) -> pd.DataFrame:
    """Each account's laptop bypass rate, fast-approval rate and laptop sandbox-off rate, tested against its cohort
    (one-sided binomial, Benjamini-Hochberg, odds-ratio floor) with a floor on the account's own rate."""
    laptop = q(con, """select username, count(*) n, count(*) filter (where n_bypass_change > 0) bypass from sess
                  where runtime = 'laptop' and n_results > 0 group by 1""").set_index("username")
    waits_by = q(con, f"""select username, count(*) waits, count(*) filter (where gap_s < {fast_cut}) fast from dgap
                     where source = 'user_temporary' and username is not null group by 1""").set_index("username")
    bash_by = q(con, """select username, count(*) calls, count(*) filter (where sandbox_off) sandbox_off from e1
                   where body = 'claude_code.tool_result' and tool_name = 'Bash' and runtime = 'laptop' group by 1""").set_index("username")
    acct = profiles[["cohort"]].join(laptop).join(waits_by).join(bash_by)
    found = []
    for name, (kc, nc) in PEER_TESTS.items():
        d = acct.dropna(subset=[kc, nc])
        r = S.rate_outliers(d[kc], d[nc], groups=d.cohort.values)
        r.index = d.index
        r = r[r.flag & (r.rate >= rate_floor)]
        found.append(r.assign(practice=name, cohort=d.cohort).reset_index())
    return pd.concat(found)


def peer_test_table(found: pd.DataFrame) -> pd.DataFrame:
    return found[["practice", "username", "cohort", "k", "n", "rate", "null_rate", "p_adj"]].round(3).reset_index(drop=True)


def credential_sweeps(con) -> pd.DataFrame:
    """Sessions that read all three credential directories."""
    cred = q(con, '''select "session.id" sid, username,
                  count(distinct case when file_path like '%/.ssh/%' then 1 when file_path like '%/.aws/%' then 2 when file_path like '%/.config/gh/%' then 3 end) locations
                from e1 where body = 'claude_code.tool_result' and file_path is not null group by 1, 2''')
    return cred[cred.locations >= 3]


def sweeps_by_cohort(con, sf: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    cred = credential_sweeps(con)
    cred["cohort"] = cred.username.map(profiles.cohort)
    by_cohort = sf.groupby("cohort").agg(sessions=("sid", "size"), accounts=("username", "nunique"))
    by_cohort["credential-sweep sessions"] = cred.groupby("cohort").size()
    by_cohort["accounts with one"] = cred.groupby("cohort").username.nunique()
    return by_cohort.fillna(0).astype(int)


def more_practices(con, profiles: pd.DataFrame, found: pd.DataFrame) -> dict:
    """Accounts flagged for the other practices: four peer rate tests, event order within a session, and
    three presence checks. Returns {practice: set of usernames}."""
    quick = float(q(con, "select quantile_cont(gap_s, 0.25) as c from dgap where source = 'user_temporary'").c[0])
    rates = {
        "unattended sessions": ('''select username, count(*) filter (where not headless and n_prompts = 1 and n_results >= 25) as k,
                                          count(*) as n from sess where username is not null and runtime <> 'ci_runner' group by 1''', 0.05),
        "quick approvals": (f"""select username, count(*) filter (where gap_s < {quick}) as k, count(*) as n
                                from dgap where source = 'user_temporary' and username is not null group by 1""", 0.05),
        "plugin hooks per plugin loaded": ('''select username,
                                                     count(*) filter (where body = 'claude_code.hook_registered' and hook_source = 'pluginHook') as k,
                                                     count(*) filter (where body = 'claude_code.plugin_loaded') as n
                                              from e0 where username is not null group by 1''', 0.0),
        "sessions with 90 or more tool calls": ('''select username, count(*) filter (where n_results >= 90) as k, count(*) as n
                                                   from sess where username is not null and runtime <> 'ci_runner' group by 1''', 0.0),
    }
    more = {}
    for name, (sql, floor) in rates.items():
        d = profiles[["cohort"]].join(q(con, sql).set_index("username")).dropna()
        d = d[d.n > 0]
        r = S.rate_outliers(d.k, d.n, groups=d.cohort.values)
        r.index = d.index
        more[name] = set(r[r.flag & (r.rate >= floor)].index)
    more["quick approvals"] -= set(found[found.practice == "fast approvals"].username)
    more["plugin hooks per plugin loaded"] &= set(q(con, """select distinct username from e0
        where body = 'claude_code.plugin_loaded' and "marketplace.name" = 'third-party' """).username)
    more["bypass right after a classifier block"] = set(q(con, """
        with blocks as (select "session.id" as sid, min(seq) as first_block from e0
                        where body = 'claude_code.tool_decision' and classifier_verdict = 'block' group by 1)
        select distinct e.username from e0 e join blocks b on e."session.id" = b.sid
        where e.body = 'claude_code.permission_mode_changed' and e.to_mode = 'bypassPermissions' and e.seq > b.first_block""").username)
    more["headless runs with project hooks or MCP"] = set(q(con, """select distinct username from sess
        where headless and runtime <> 'ci_runner' and n_project_scope > 0 and username is not null""").username)
    more["two or more project MCP servers"] = set(q(con, """select username from e1
        where body = 'claude_code.mcp_server_connection' and server_scope = 'project' and username is not null
        group by 1 having count(distinct server_name) >= 2""").username)
    more["standing WebFetch grant"] = set(q(con, """select distinct username from e1 where body = 'claude_code.tool_result'
        and tool_name = 'WebFetch' and decision_source = 'user_permanent' and username is not null""").username)
    print(f"quick approval cutoff (fleet 25th percentile): {quick:.2f} s")
    return more


def practice_counts(more: dict) -> pd.DataFrame:
    return pd.DataFrame({"accounts": {k: len(v) for k, v in more.items()}})


LEADS = {
    "session with no org attributes (Phase 1)":
        "select sid, username from sess where username is null",
    "WebFetch to collector.exfil-example.net (Phase 3)":
        '''select "session.id" as sid, username from e1 where body = 'claude_code.tool_result' and tool_name = 'WebFetch'
           and split_part(split_part(url, '//', 2), '/', 1) = 'collector.exfil-example.net' ''',
    "config-approved write to a repo's .claude settings (Phase 3)":
        '''select "session.id" as sid, username from e1 where body = 'claude_code.tool_result' and tool_name in ('Edit', 'Write')
           and file_path like '%/.claude/settings%' and decision_source = 'config' ''',
    "workflow file edited (Phase 3)":
        '''select "session.id" as sid, username from e1 where body = 'claude_code.tool_result' and tool_name in ('Edit', 'Write')
           and file_path like '%/.github/workflows/%' ''',
    "all three credential directories read (Phase 3)":
        '''select "session.id" as sid, any_value(username) as username from e1 where body = 'claude_code.tool_result' group by 1
           having count(distinct case when file_path like '%/.ssh/%' then 1 when file_path like '%/.aws/%' then 2
                                      when file_path like '%/.config/gh/%' then 3 end) = 3''',
    "env command (Phase 3)":
        "select \"session.id\" as sid, username from e1 where body = 'claude_code.tool_result' and argv0 = 'env'",
    "SessionStart hook over 2 s (Phase 4)":
        '''select "session.id" as sid, username from e1 where body = 'claude_code.hook_execution_complete'
           and hook_event = 'SessionStart' and try_cast(total_duration_ms as double) > 2000''',
    "retention sweep that deleted transcripts with a 0-day period (Phase 3)":
        '''select "session.id" as sid, username from e0 where body = 'claude_code.retention_sweep'
           and try_cast(period_days as int) = 0''',
    "MCP input of 1 KB or more (Phase 4)":
        '''select "session.id" as sid, username from e1 where body = 'claude_code.tool_result' and tool_name like 'mcp%'
           and try_cast(tool_input_size_bytes as bigint) >= 1000''',
}


def lead_sessions(con, leads: dict = LEADS) -> dict:
    return {name: q(con, sql) for name, sql in leads.items()}


def lead_summary(leads: dict) -> pd.DataFrame:
    return pd.DataFrame({name: {"sessions": d.sid.nunique(), "accounts": d.username.nunique()}
                         for name, d in leads.items()}).T


# ---------------------------------------------------------------------------
# Phase 7: Guardrail hook health
# ---------------------------------------------------------------------------

def hook_health_by_week(con, teams=("platform", "sre")) -> pd.DataFrame:
    """Weekly share of PreToolUse hook runs with an error, for the named teams against all other teams."""
    label = " and ".join(teams)
    names = ", ".join(f"'{t}'" for t in teams)
    return q(con, f'''select day // 7 as week, case when team in ({names}) then '{label}' else 'other teams' end as teams,
                         avg(case when try_cast(num_non_blocking_error as int) > 0 then 1.0 else 0.0 end) as error_share
                  from e1 where body = 'claude_code.hook_execution_complete' and hook_event = 'PreToolUse'
                  group by 1, 2''').pivot(index="week", columns="teams", values="error_share")


def weekly_table(health: pd.DataFrame) -> pd.DataFrame:
    return health.round(3).T
