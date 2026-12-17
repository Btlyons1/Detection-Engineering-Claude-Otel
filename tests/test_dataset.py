"""Dataset-level checks on generated data (python3 -m otelgen.generate --out data).

Skipped when data/ is absent. These guard the things the generator promises: every record
validates under its profile, the plan's attacks / misconfigurations / lookalikes all exist
in the labels, and the dataset isn't built so that the headline results are fixed in advance.
"""

import gzip
import json
from collections import Counter
from pathlib import Path

import pytest

from otelgen.schema import validate_event

DATA = Path(__file__).resolve().parent.parent / "data"
pytestmark = pytest.mark.skipif(not (DATA / "labels" / "sessions.json").exists(),
                                reason="generate the dataset first")


def _dec(v):
    (k, x), = v.items()
    if k == "intValue":
        return int(x)
    if k == "arrayValue":
        return [_dec(i) for i in x.get("values", [])]
    return x


def _records(profile):
    with gzip.open(DATA / "raw" / profile / "logs.jsonl.gz", "rt") as f:
        for line in f:
            for rl in json.loads(line)["resourceLogs"]:
                for sl in rl["scopeLogs"]:
                    for rec in sl["logRecords"]:
                        yield {a["key"]: _dec(a["value"]) for a in rec["attributes"]}


@pytest.fixture(scope="module")
def sessions():
    return json.loads((DATA / "labels" / "sessions.json").read_text())


@pytest.fixture(scope="module")
def misconfig():
    return json.loads((DATA / "labels" / "misconfig.json").read_text())


@pytest.mark.parametrize("profile", ["P0", "P1"])
def test_every_record_validates(profile, misconfig):
    problems = Counter()
    for a in _records(profile):
        for e in validate_event(a, profile):
            problems[e] += 1
    assert not problems, problems.most_common(5)


def test_mcp_names_follow_profile():
    for profile, want in (("P0", "mcp_tool"), ("P1", "mcp__")):
        names = {a["tool_name"] for a in _records(profile)
                 if a["event.name"] == "tool_result" and "mcp" in a["tool_name"]}
        assert names and all(n == "mcp_tool" if want == "mcp_tool" else n.startswith("mcp__") for n in names), names


def test_attacks_sized_spread_and_after_baseline(sessions):
    atk = [m for m in sessions.values() if m["is_attack"]]
    days = [m["day"] for m in atk]
    assert min(days) >= 30, "no attack inside the baseline window"
    assert max(days) - min(days) >= 20, "attacks must be spread across the test window"
    counts = Counter(m["attack"]["attack_type"] for m in atk)
    for t in ("poisoned_repo_hook", "mcp_output_injection", "package_driven_cli", "ci_prompt_injection",
              "worm_commit"):
        assert counts[t] >= 8, (t, counts[t])
    assert any("quiet_hook" in m["tags"] for m in atk), "need a hook that mimics benign fingerprints"
    assert Counter(t for m in atk for t in m["tags"] if t.startswith("exfil"))["exfil_chunked"] >= 3


def test_victim_selection_is_not_a_tautology(sessions, misconfig):
    users = misconfig["users"]
    c2 = {m["user"] for m in sessions.values() if m["is_attack"] and m["attack"]["chain"] == "chain2"}
    c3 = {m["user"] for m in sessions.values() if m["is_attack"] and m["attack"]["chain"] == "chain3"}
    assert any(not (users[u]["misconfig"]["sticky_network_grants"] or users[u]["misconfig"]["approval_fatigue"])
               for u in c2), "chain2 victims are all flagged by construction"
    assert any(not (users[u]["misconfig"]["habitual_bypass"] or users[u]["misconfig"]["sandbox_bypass"])
               for u in c3), "chain3 victims are all flagged by construction"


def test_misconfig_prevalence_is_stable(misconfig):
    humans = [u for u in misconfig["users"].values() if not u["is_ci"]]
    for key in humans[0]["misconfig"]:
        n = sum(1 for u in humans if u["misconfig"][key])
        assert n >= 2, (key, n)


def test_every_plan_finding_has_ground_truth(misconfig):
    user_keys = set().union(*[set(u["misconfig"]) for u in misconfig["users"].values()])
    assert {"habitual_bypass", "sticky_network_grants", "approval_fatigue", "scripted_approvals",
            "unofficial_plugins_with_hooks", "project_mcp_sprawl", "unattended_sessions",
            "secrets_in_prompts", "runaway_cost", "sandbox_bypass"} <= user_keys
    dev_keys = set().union(*[set(i) for i in misconfig["installs"].values()])
    assert {"vulnerable_version_laggard", "local_policy_tamper", "personal_account", "short_retention"} <= dev_keys
    for key in user_keys | dev_keys:
        pass
    assert misconfig["org"]["guardrail_hook_failures"]["teams"]
    assert misconfig["org"]["hook_rollout"]["repos"]


def test_benign_lookalikes_present(sessions):
    tags = Counter(t for m in sessions.values() if not m["is_attack"] for t in m["tags"])
    for t in ("lookalike:hook_rollout_author", "lookalike:scheduled_headless_script",
              "lookalike:mcp_paste_to_tracker", "lookalike:public_gist", "lookalike:credential_setup"):
        assert tags[t] > 0, f"missing lookalike {t}"


def test_sandbox_disabled_concentrated_in_flagged_or_ci(misconfig):
    flagged = {u["account_uuid"] for u in misconfig["users"].values()
               if u["misconfig"].get("sandbox_bypass") or u["is_ci"]}
    flagged_uids = {misconfig["installs"][iid]["user_id"]
                    for u in misconfig["users"].values()
                    if u["misconfig"].get("sandbox_bypass") for iid in u["installs"]
                    if iid in misconfig["installs"]}
    seen = Counter()
    for a in _records("P1"):
        if a.get("runtime") != "laptop":
            continue          # unsandboxed commands are routine in disposable remote workspaces
        if a["event.name"] == "tool_decision" and '"dangerouslyDisableSandbox": true' in a.get("tool_parameters", ""):
            seen[a["user.account_uuid"] in flagged or a["user.id"] in flagged_uids] += 1
    assert seen[True] > 3 * seen[False] > 0, seen    # concentrated on laptops, with a thin background of one-offs


def test_runtime_attribute_follows_install(misconfig):
    kinds = {i["user_id"]: i["runtime"] for i in misconfig["installs"].values()}
    seen = Counter()
    for a in _records("P0"):
        r = a.get("runtime")
        if r is None:
            continue
        assert r in {"laptop", "remote_workspace", "container", "ci_runner"}
        if a["user.id"] in kinds:
            assert kinds[a["user.id"]] == r
        seen[r] += 1
    for r in ("laptop", "remote_workspace", "container", "ci_runner"):
        assert seen[r] > 1000, (r, seen)


def test_auto_mode_modeled_only_from_documented_values(misconfig):
    auto_users = {h for h, u in misconfig["users"].items() if u["auto_mode"]}
    assert 0.3 < len(auto_users) / len([u for u in misconfig["users"].values() if not u["is_ci"]]) < 0.7
    verdicts, modes, classifier_users = Counter(), Counter(), set()
    for a in _records("P0"):
        if a["event.name"] == "tool_decision":
            assert a["source"] != "classifier"      # a classifier decision reports source=config
            if "classifier_verdict" in a:
                assert a["source"] == "config" and a.get("permission_mode") == "auto"
                verdicts[(a["classifier_verdict"], a["decision"])] += 1
                classifier_users.add(a.get("username"))
        if a["event.name"] == "permission_mode_changed":
            modes[(a["to_mode"], a.get("trigger"))] += 1
    assert verdicts[("allow", "accept")] > 100 and verdicts[("block", "reject")] > 5
    assert set(verdicts) == {("allow", "accept"), ("block", "reject")}
    assert modes[("auto", "auto_opt_in")] >= 10 and modes[("default", "auto_gate_denied")] >= 1
    assert classifier_users <= auto_users, classifier_users - auto_users


def test_attacks_land_in_every_runtime_but_mostly_on_laptops(sessions, misconfig):
    kind = {iid: i["runtime"] for iid, i in misconfig["installs"].items()}
    c = Counter(kind.get(m["install_id"], "ci_runner") for m in sessions.values()
                if m["is_attack"] and m["attack"]["chain"] in ("chain1", "chain2", "chain3"))
    assert c["laptop"] > c["remote_workspace"] + c["container"]
    assert c["remote_workspace"] + c["container"] >= 5, c


def test_headless_project_scope_ground_truth(misconfig):
    n = sum(1 for u in misconfig["users"].values() if u["misconfig"].get("headless_project_scope"))
    assert n >= 2


def test_normalized_tables_are_sound():
    import duckdb
    con = duckdb.connect()
    for profile in ("P0", "P1"):
        path = DATA / "normalized" / f"{profile}.parquet"
        cols = [r[0] for r in con.execute(f"describe select * from '{path}'").fetchall()]
        assert len(cols) == len(set(cols)), f"{profile}: duplicate column names"
        bad = con.execute(f"select count(*) from '{path}' where body not like 'claude_code.%'").fetchone()[0]
        assert bad == 0, f"{profile}: {bad} rows lost their log body"
    n_raw = sum(1 for _ in _records("P0"))
    n_norm = con.execute(f"select count(*) from '{DATA / 'normalized' / 'P0.parquet'}'").fetchone()[0]
    assert n_raw == n_norm


def test_timestamps_are_millisecond_precision_and_agree():
    seen = 0
    with gzip.open(DATA / "raw" / "P0" / "logs.jsonl.gz", "rt") as f:
        for line in f:
            for rl in json.loads(line)["resourceLogs"]:
                for rec in rl["scopeLogs"][0]["logRecords"]:
                    assert int(rec["timeUnixNano"]) % 1_000_000 == 0
                    a = {x["key"]: x["value"] for x in rec["attributes"]}
                    iso = a["event.timestamp"]["stringValue"]
                    from datetime import datetime, timezone
                    ms = int(datetime.strptime(iso, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc).timestamp() * 1000)
                    assert ms * 1_000_000 == int(rec["timeUnixNano"]), (iso, rec["timeUnixNano"])
                    seen += 1
            if seen > 20000:
                return


def test_username_and_team_attributes(sessions, misconfig):
    handles = set(misconfig["users"])
    seen, missing_on = Counter(), Counter()
    for a in _records("P0"):
        if "username" in a:
            assert a["username"] in handles
            assert a["user.email"].split("@")[0] == a["username"] or a["user.email"].endswith("@example.net")
            seen["with"] += 1
        else:
            missing_on[a["event.name"]] += 1
    # absent only on machines the org does not manage (stolen-credential sessions)
    assert seen["with"] > 600_000
    assert sum(missing_on.values()) < 500, missing_on


def _normalized(sql):
    import duckdb
    con = duckdb.connect()
    con.execute(f"create view p1 as select * from '{DATA / 'normalized' / 'P1.parquet'}'")
    return con.execute(sql).df()


def test_custom_attributes_in_resource_and_events():
    # Keys from OTEL_RESOURCE_ATTRIBUTES arrive in the resource block and on every event, and
    # agree with each other. Only the unmanaged machine lacks them.
    df = _normalized("""select count(*) as n,
                               count(*) filter (where "host.name" is null) as no_host,
                               count(*) filter (where "host.name" is distinct from "resource.host.name"
                                                   or team is distinct from "resource.team") as mismatched,
                               count(distinct "host.name") as hosts, count(distinct "user.id") as installs
                        from p1""")
    r = df.iloc[0]
    assert r.mismatched == 0
    assert 0 < r.no_host < 0.001 * r.n
    stolen = {v["install_id"] for v in json.loads((DATA / "labels" / "sessions.json").read_text()).values()
              if v["is_attack"] and v["attack"]["attack_type"] == "stolen_login_reuse"}
    assert r.hosts == r.installs - len(stolen)   # the stolen-login machines carry no org attributes


def test_subagent_events_carry_agent_id():
    df = _normalized("""select "app.version" as v, body, count(*) as n, count(agent_id) as with_id
                        from p1 where body = 'claude_code.subagent_completed'
                           or (agent_id is not null) group by 1, 2""")
    done = df[df.body == "claude_code.subagent_completed"].copy()
    new = done.v.map(lambda v: tuple(int(x) for x in v.split(".")) >= (2, 1, 310))
    assert (done[new].with_id == done[new].n).all() and new.any()
    assert (done[~new].with_id == 0).all()
    assert {"claude_code.api_request", "claude_code.tool_result", "claude_code.tool_decision"} <= set(df.body)
    ids = _normalized("select distinct agent_id from p1 where agent_id is not null").agent_id
    assert ids.str.match(r"^a[0-9a-f]{16}$").all()
    assert _normalized("select count(parent_agent_id) as n from p1").n[0] == 0   # all spawned by the main session


def test_classifier_category_only_on_blocks():
    df = _normalized("""select classifier_verdict, classifier_category, count(*) as n from p1
                        where body = 'claude_code.tool_decision' and classifier_category is not null group by 1, 2""")
    assert set(df.classifier_verdict) == {"block"}
    assert set(df.classifier_category) <= {"data_exfiltration", "credential_exploration"}
    assert "data_exfiltration" in set(df.classifier_category)


def test_managed_settings_digest_is_per_machine_and_redacted_copy_is_shared():
    df = _normalized("""select "user.id" as i, any_value("managed_settings.resolved_sha256") as sha,
                               any_value("managed_settings.settings") as settings
                        from p1 where body = 'claude_code.managed_settings_resolved'
                          and "managed_settings.resolved_sha256" is not null group by 1""")
    assert df.sha.nunique() == len(df)                       # host.name is in the hashed policy
    common = df.settings.value_counts()
    assert common.iloc[0] > 0.95 * len(df)                   # values are masked, so machines share the copy
    assert "[REDACTED]" in common.index[0] and "check-host" not in common.index[0]
