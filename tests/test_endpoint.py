"""Endpoint data and the joins to Claude Code telemetry (needs generated data)."""

from pathlib import Path

import pytest

from otelbaseline import baseline, endpoint, rules

DATA = Path(__file__).resolve().parent.parent / "data"
pytestmark = pytest.mark.skipif(not (DATA / "endpoint" / "process.parquet").exists(), reason="generate the dataset first")


@pytest.fixture(scope="module")
def con():
    c = baseline.connect()
    endpoint.connect_endpoint(c)
    return c


def test_every_bash_call_joins_to_one_shell_by_traceparent(con):
    r = endpoint.traceparent_join(con).iloc[0]
    assert r.bash_calls > 0 and r.one_shell == r.bash_calls == r.command_agrees


def test_hook_rule_with_destination_baseline_flags_only_the_worm(con):
    r = endpoint.hook_rule(con).iloc[1]
    assert r["benign runs"] == 0 and r["harvest stages"] == 4


def test_r11_misses_are_visible_on_the_endpoint(con):
    labels = rules.load_labels()
    flagged = rules.flag_labels(labels, rules.apply_rules(rules.build_signals(con)))
    missed = endpoint.misses_on_endpoint(con, labels, flagged["r11"])
    attack = labels.is_attack.to_numpy()
    assert len(missed) == int((attack & ~flagged["r11"]).sum()) and (missed.credential_files_read == 4).all()


def test_ci_runners_and_containers_have_no_endpoint_data(con):
    n = con.execute("""select count(*) from proc where host like 'ci-runner-%' or host like 'devcontainer-%'""").fetchone()[0]
    assert n == 0


def test_in_prompt_hooks_carry_the_interaction_span_and_session_start_hooks_none(con):
    """Live 2.1.339: a PreToolUse hook inherited TRACEPARENT naming the prompt's claude_code.interaction span,
    and the SessionStart hook inherited none."""
    r = con.execute("""
        with h as (select p.cmdline, p.traceparent from proc p join proc c on c.process_guid = p.parent_guid
                   where c.image = 'claude' and p.cmdline like 'sh -c %')
        select count(*) filter (where cmdline like '%audit-log.sh%') as pre,
               count(*) filter (where cmdline like '%audit-log.sh%' and traceparent in
                   (select '00-' || trace_id || '-' || span_id || '-01' from spans
                    where name = 'claude_code.interaction')) as pre_joined,
               count(*) filter (where cmdline like '%session-setup.sh%' or cmdline like '%print-env-info.sh%') as start,
               count(*) filter (where (cmdline like '%session-setup.sh%' or cmdline like '%print-env-info.sh%')
                                and traceparent is not null) as start_traced
        from h""").fetchone()
    pre, pre_joined, start, start_traced = r
    assert pre > 0 and pre_joined == pre
    assert start > 0 and start_traced == 0
