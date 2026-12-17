"""Feature views over the normalized Claude Code tables, built in DuckDB.

build_views(con) expects views p0 and p1 (the normalized P0 and P1 tables) and creates:

  e0, e1      the events with day, ordering, and numeric helper columns added, and the fields of the tool
              details parsed out of their JSON (file_path, url, bash_command, argv0, sandbox_off, mcp_server)
  sess        one row per session, from P0 columns only (so it works on any profile)
  dgap        one row per human-answered permission decision, with the wait before it

Everything here is computed from telemetry. Nothing reads label files.
"""

from datetime import date

DEFAULT_START = date(2026, 7, 20)


def _field(column: str, key: str) -> str:
    """One string key of a JSON column. When the value was cut off and is no longer valid JSON,
    the key is read from the raw text, which works for keys that come before the cut."""
    raw = f"""nullif(split_part(split_part({column}, '"{key}": "', 2), '"', 1), '')"""
    return f"case when json_valid({column}) then json_extract_string({column}, '$.{key}') else {raw} end"


def _events_sql(src: str, start: date) -> str:
    return f"""
    select *,
           cast("event.sequence" as bigint) as seq,
           epoch(time) as t,
           cast(floor((epoch(time) - epoch(timestamptz '{start} 00:00:00+00')) / 86400) as integer) as day,
           {_field('tool_input', 'file_path')} as file_path,
           {_field('tool_input', 'url')} as url,
           coalesce({_field('tool_parameters', 'full_command')}, {_field('tool_parameters', 'bash_command')}) as bash_command,
           split_part(coalesce({_field('tool_parameters', 'full_command')}, {_field('tool_parameters', 'bash_command')}), ' ', 1) as argv0,
           try_cast({_field('tool_parameters', 'dangerouslyDisableSandbox')} as boolean) as sandbox_off,
           {_field('tool_parameters', 'mcp_server_name')} as mcp_server
    from {src}"""


def build_views(con, window_start: date = DEFAULT_START, window_days: int = 61) -> None:
    con.execute(f"create or replace view e0 as {_events_sql('p0', window_start)}")
    con.execute(f"create or replace view e1 as {_events_sql('p1', window_start)}")
    con.execute(f"create or replace macro window_days() as {window_days}")

    con.execute("""
    create or replace view sess as
    select
      "session.id"                                   as sid,
      any_value(username)                            as username,
      any_value("user.account_uuid")                 as account_uuid,
      any_value("user.id")                           as install_id,
      any_value(team)                                as team,
      any_value("organization.id")                   as org_id,
      min(time)                                      as t0,
      max(time)                                      as t1,
      min(day)                                       as day,
      max(t) - min(t)                                as duration_s,
      count(*)                                       as n_events,
      count(*) filter (where body = 'claude_code.user_prompt')                        as n_prompts,
      count(*) filter (where body = 'claude_code.tool_result')                        as n_results,
      count(*) filter (where body = 'claude_code.tool_decision')                      as n_decisions,
      count(*) filter (where body = 'claude_code.tool_decision' and source = 'user_reject') as n_reject,
      count(*) filter (where body = 'claude_code.tool_decision' and source = 'user_abort')  as n_abort,
      count(*) filter (where body = 'claude_code.tool_result' and decision_source = 'user_temporary') as n_prompted,
      count(*) filter (where body = 'claude_code.tool_result' and decision_source = 'user_permanent') as n_perm,
      count(*) filter (where body = 'claude_code.tool_result' and decision_source = 'config')         as n_config,
      count(*) filter (where body = 'claude_code.tool_result' and tool_name = 'Bash')                 as n_bash,
      count(*) filter (where body = 'claude_code.tool_result' and success = 'false')                  as n_fail,
      count(*) filter (where body = 'claude_code.tool_result' and error_type = 'Error:ENOENT')        as n_enoent,
      count(*) filter (where body = 'claude_code.tool_result' and tool_name = 'WebFetch')             as n_webfetch,
      count(*) filter (where body = 'claude_code.tool_result' and tool_name like 'mcp%')              as n_mcp,
      count(*) filter (where body = 'claude_code.permission_mode_changed'
                         and to_mode = 'bypassPermissions')                                           as n_bypass_change,
      count(*) filter (where body = 'claude_code.api_error')                          as n_api_error,
      coalesce(sum(try_cast(cost_usd as double)) filter (where body = 'claude_code.api_request'), 0) as cost_usd,
      max(try_cast(tool_input_size_bytes as bigint)) filter (where body = 'claude_code.tool_result') as max_input_bytes,
      (max("terminal.type") is null)                                                  as headless,
      any_value(runtime)                                                              as runtime,
      count(*) filter (where body = 'claude_code.tool_decision' and classifier_verdict = 'block') as n_classifier_block,
      count(*) filter (where body = 'claude_code.tool_decision' and classifier_verdict = 'allow') as n_classifier,
      count(*) filter (where (body = 'claude_code.hook_registered' and hook_source = 'projectSettings')
                          or (body = 'claude_code.mcp_server_connection' and server_scope = 'project')) as n_project_scope
    from e0
    group by 1""")

    # The wait before a permission decision: the time since the previous event in the same
    # process. A decision a person answers follows the previous event by however long they took.
    con.execute("""
    create or replace view dgap as
    select sid, username, team, install_id, day, seq, source, tool_name, gap_s
    from (
      select "session.id" as sid, username, team, "user.id" as install_id, day, seq, body, source,
             tool_name, t - lag(t) over (partition by "session.id" order by seq) as gap_s
      from e0
    )
    where body = 'claude_code.tool_decision'
      and source in ('user_temporary', 'user_permanent', 'user_reject', 'user_abort')
      and gap_s is not null""")
