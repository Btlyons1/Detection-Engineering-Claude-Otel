"""Helpers for claude_otel_endpoint.ipynb: joining Claude Code telemetry to endpoint telemetry.

The OTel side is the Part 2 dataset (views e1 and sess from `baseline.connect`) plus the P2 spans. The
endpoint side is the EDR-style process, file and network tables the generator writes for laptops and
remote workspaces. Labels are read only for scoring.
"""

import pandas as pd

from .baseline import q

CRED_PREFIXES = ("~/.aws/", "~/.ssh/", "~/.config/gh/", "~/.config/gcloud/", "~/.kube/", "~/.npmrc",
                 "~/.docker/", "~/.claude.json")


def connect_endpoint(con, data_dir: str = "data") -> None:
    """Views proc, efile, net and spans over the endpoint tables and normalized spans, and truth over the
    endpoint labels (pid to session and stage, for scoring only)."""
    con.execute(f"create or replace view proc as select * from '{data_dir}/endpoint/process.parquet'")
    con.execute(f"create or replace view efile as select * from '{data_dir}/endpoint/file.parquet'")
    con.execute(f"create or replace view net as select * from '{data_dir}/endpoint/network.parquet'")
    con.execute(f"create or replace view spans as select * from '{data_dir}/normalized/spans.parquet'")
    con.execute(f"create or replace view truth as select * from '{data_dir}/labels/endpoint_truth.parquet'")
    cred = " or ".join(f"path like '{p}%'" for p in CRED_PREFIXES)
    con.execute(f"create or replace macro is_cred(path) as ({cred})")


def endpoint_inventory(con) -> pd.DataFrame:
    """What the endpoint tables hold, and how much of the OTel data falls on hosts that have an EDR."""
    hosts = q(con, "select count(distinct host) as n from proc").n[0]
    otel = q(con, """select count(distinct "session.id") as sessions,
                            count(distinct "session.id") filter (where "host.name" in (select distinct host from proc)) as on_edr
                     from e1""")
    print(f"{hosts} hosts with an EDR; {int(otel.on_edr[0])} of {int(otel.sessions[0])} OTel sessions ran on one")
    return q(con, """select 'process starts' as table_, count(*) as rows, count(distinct host) as hosts from proc
                     union all select 'credential file reads', count(*), count(distinct host) from efile
                     union all select 'outbound connections', count(*), count(distinct host) from net""").set_index("table_")


BASH = """select r."session.id" as sid, r."host.name" as host, r.tool_use_id,
                 r.time - to_milliseconds(cast(r.duration_ms as bigint)) as started, r.bash_command
          from e1 r where r.body = 'claude_code.tool_result' and r.tool_name = 'Bash'
            and r."host.name" in (select distinct host from proc)"""


def traceparent_join(con) -> pd.DataFrame:
    """Bash tool calls joined to the process they started: tool_use_id to its claude_code.tool.execution span,
    the span to the W3C trace context, and that to the TRACEPARENT the process inherited."""
    return q(con, f"""
        with b as ({BASH}),
        tp as (select b.*, '00-' || s.trace_id || '-' || s.span_id || '-01' as traceparent
               from b left join spans s on s.name = 'claude_code.tool.execution' and s.tool_use_id = b.tool_use_id),
        m as (select tp.tool_use_id, count(p.process_guid) filter (where p.image = 'zsh') as shells,
                     count(p.process_guid) filter (where p.image <> 'zsh') as children,
                     bool_or(p.cmdline = '/bin/zsh -c ' || tp.bash_command) as same_command
              from tp left join proc p on p.traceparent = tp.traceparent and p.host = tp.host group by 1)
        select count(*) as bash_calls, count(*) filter (where shells = 1) as one_shell,
               count(*) filter (where shells = 0) as no_process,
               count(*) filter (where shells = 1 and same_command) as command_agrees,
               sum(children) as child_processes_attributed
        from m""")


def time_join(con, window_s: float = 2.0) -> pd.DataFrame:
    """The same Bash calls joined the usual way, on host and a time window around the call's start, first to
    any process and then only to shells whose parent is Claude Code. Correct means the window holds the
    process the TRACEPARENT join found."""
    rows = []
    for scope, cond in (("any process on the host", "true"),
                        ("shells started by Claude Code", "p.image = 'zsh' and p.parent_guid in (select process_guid from proc where image = 'claude')")):
        r = q(con, f"""
            with b as ({BASH}),
            tp as (select b.*, '00-' || s.trace_id || '-' || s.span_id || '-01' as traceparent
                   from b join spans s on s.name = 'claude_code.tool.execution' and s.tool_use_id = b.tool_use_id),
            c as (select tp.tool_use_id, count(p.process_guid) as candidates, bool_or(p.traceparent = tp.traceparent) as has_right
                  from tp left join proc p on p.host = tp.host and {cond}
                       and p.time between tp.started - to_milliseconds({int(window_s * 1000)})
                                      and tp.started + to_milliseconds({int(window_s * 1000)})
                  group by 1)
            select count(*) as bash_calls, avg(candidates) as mean_candidates,
                   avg(case when candidates = 1 and has_right then 1.0 else 0 end) as one_and_right,
                   avg(case when candidates > 1 then 1.0 else 0 end) as ambiguous,
                   avg(case when not has_right or has_right is null then 1.0 else 0 end) as missed
            from c""")
        r.insert(0, "joined to", scope)
        rows.append(r)
    return pd.concat(rows).set_index("joined to").round(3)


def child_attribution(con, window_s: float = 5.0) -> pd.DataFrame:
    """Processes started by a Bash call's shell, such as a package install script or a test worker. Their
    parent is the shell, so the only time-based way to place them is the nearest Bash call on the host. The
    TRACEPARENT they inherited names the tool call directly."""
    return q(con, f"""
        with b as ({BASH}),
        tp as (select b.*, '00-' || s.trace_id || '-' || s.span_id || '-01' as traceparent
               from b join spans s on s.name = 'claude_code.tool.execution' and s.tool_use_id = b.tool_use_id),
        kids as (select p.* from proc p join proc sh on sh.process_guid = p.parent_guid
                 where sh.image = 'zsh' and p.traceparent is not null),
        nearest as (select k.process_guid, k.traceparent as truth, tp.traceparent as guess,
                           row_number() over (partition by k.process_guid order by abs(epoch(k.time) - epoch(tp.started))) as rk
                    from kids k join tp on tp.host = k.host
                         and tp.started between k.time - to_seconds({window_s}) and k.time + to_seconds({window_s}))
        select (select count(*) from kids) as child_processes,
               (select count(*) from kids k join tp on tp.traceparent = k.traceparent) as by_traceparent,
               count(*) filter (where rk = 1 and truth = guess) as by_nearest_call,
               count(*) filter (where rk = 1 and truth <> guess) as nearest_call_wrong
        from nearest""")


HOOK_DESCENDANTS = """
    with hooks as (select p.host, p.process_guid, p.time, p.cmdline as hook from proc p
                   join proc c on c.process_guid = p.parent_guid
                   where c.image = 'claude' and p.cmdline like 'sh -c %'),
    d as (select host, process_guid, hook, process_guid as hook_guid, time from hooks
          union all select p.host, p.process_guid, h.hook, h.process_guid, h.time from proc p
          join hooks h on h.process_guid = p.parent_guid)
    select * from d"""


def hook_activity(con) -> pd.DataFrame:
    """What processes started by hooks read and where they connected, grouped by hook command. Claude Code's
    telemetry records that a hook ran and how long it took, and nothing it did."""
    return q(con, f"""
        with d as ({HOOK_DESCENDANTS})
        select d.hook, count(distinct d.hook_guid) as runs, count(distinct d.host) as hosts,
               count(distinct f.path) filter (where is_cred(f.path)) as credential_files_read,
               string_agg(distinct n.dest, ', ' order by n.dest) as destinations
        from d left join efile f on f.process_guid = d.process_guid
               left join net n on n.process_guid = d.process_guid
        group by 1 order by 2 desc""").set_index("hook")


def hook_rule(con, baseline_days: int = 30) -> pd.DataFrame:
    """Flag hook runs whose processes read a credential file, first on that alone, then also requiring a
    connection to a destination no hook process reached in the first `baseline_days` of the window."""
    flagged = q(con, f"""
        with d as ({HOOK_DESCENDANTS}),
        cutoff as (select min(time) + to_days({baseline_days}) as t from proc),
        known as (select distinct n.dest from net n join d on d.process_guid = n.process_guid
                  where n.time < (select t from cutoff)),
        per_run as (
            select d.host, d.hook_guid, min(d.time) as t,
                   bool_or(is_cred(f.path)) as reads_cred,
                   bool_or(n.dest is not null and n.dest not in (select dest from known)) as new_dest
            from d left join efile f on f.process_guid = d.process_guid
                   left join net n on n.process_guid = d.process_guid
            group by 1, 2)
        select r.*, t.sid, t.stage from per_run r left join truth t on t.process_guid = r.hook_guid
        where r.t >= (select t from cutoff)""")
    harvest = q(con, f"""
        with d as ({HOOK_DESCENDANTS})
        select distinct d.hook_guid, t.sid as harvest_sid from d join truth t on t.process_guid = d.process_guid
        where t.stage = 'chain1 credential_harvest'""")
    flagged = flagged.merge(harvest, on="hook_guid", how="left")
    rows = []
    for name, f in (("credential read by a hook process", flagged.reads_cred),
                    ("credential read and a destination new since the baseline", flagged.reads_cred & flagged.new_dest)):
        hit = flagged[f.fillna(False).astype(bool)]
        attack = hit.stage.notna()
        rows.append({"rule": name, "hook runs flagged": len(hit), "attack sessions": int(hit[attack].sid.nunique()),
                     "harvest stages": int(hit.harvest_sid.dropna().nunique()), "benign runs": int((~attack).sum())})
    print(f"hook runs after the {baseline_days}-day baseline: {len(flagged)}")
    return pd.DataFrame(rows).set_index("rule")


def misses_on_endpoint(con, labels: pd.DataFrame, flagged_r11: pd.Series) -> pd.DataFrame:
    """r11's missed attack sessions, and what the endpoint recorded for each: processes, credential reads and
    connections attributed to that session in the endpoint labels."""
    attack = labels.is_attack
    missed = labels[attack & ~pd.Series(flagged_r11, index=labels.index).astype(bool)]
    con.register("missed_v", missed.reset_index()[["sid", "stage"]])
    return q(con, """
        select m.stage, m.sid, count(distinct p.process_guid) as processes,
               count(distinct f.path) filter (where is_cred(f.path)) as credential_files_read,
               string_agg(distinct n.dest, ', ' order by n.dest) as destinations,
               string_agg(distinct p.cmdline, ' | ' order by p.cmdline) filter (where p.image <> 'claude') as commands
        from missed_v m left join truth t on t.sid = m.sid
             left join proc p on p.process_guid = t.process_guid
             left join efile f on f.process_guid = t.process_guid
             left join net n on n.process_guid = t.process_guid
        group by 1, 2 order by 1, 2""").set_index(["stage", "sid"])


def launch_parents(con) -> pd.DataFrame:
    """What launched Claude Code: headless runs by parent, which separates a package install script from a
    developer's scheduled job."""
    return q(con, """
        select p.parent_cmdline as launched_by, p.cmdline, count(*) as sessions, count(distinct p.host) as hosts,
               count(*) filter (where t.stage is not null) as attack_sessions
        from proc p left join truth t on t.process_guid = p.process_guid
        where p.image = 'claude' group by 1, 2 order by 3 desc""").set_index(["launched_by", "cmdline"])
