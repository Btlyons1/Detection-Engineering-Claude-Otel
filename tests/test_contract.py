"""Contract tests: rendered telemetry must match the Claude Code schema under every profile."""

import json
import random
from collections import defaultdict
from datetime import datetime

import pytest

from otelgen.emitter import SessionEmitter
from otelgen.renderer import render_logs
from otelgen.schema import load_schema, validate_event

PROFILES = ["P0", "P1", "P2", "P3"]


def _decode(v):
    (kind, val), = v.items()
    if kind == "intValue":
        return int(val)
    if kind == "arrayValue":
        return [_decode(x) for x in val.get("values", [])]
    return val


def decode_lines(lines):
    out = []
    for line in lines:
        req = json.loads(line)
        for rl in req["resourceLogs"]:
            for sl in rl["scopeLogs"]:
                for rec in sl["logRecords"]:
                    attrs = {a["key"]: _decode(a["value"]) for a in rec["attributes"]}
                    out.append((rec, attrs))
    return out


def smoke_session():
    rng = random.Random(7)
    ctx = {
        "user.id": "a" * 64, "session.id": "11111111-1111-4111-8111-111111111111",
        "organization.id": "22222222-2222-4222-8222-222222222222",
        "user.account_uuid": "33333333-3333-4333-8333-333333333333",
        "user.account_id": "user_01TESTACCOUNT", "user.email": "dev@example.com",
        "terminal.type": "vscode", "app.version": "2.1.285", "app.entrypoint": "cli",
        "vcs.repository.name": "payments-api", "vcs.owner.name": "acme-fictional",
        "vcs.provider.name": "github", "team": "payments",
    }
    em = SessionEmitter(ctx, datetime(2026, 3, 2, 9, 30), rng, install_id="inst-1")
    em.user_prompt("fix the flaky test in test_ledger.py")
    em.api_request("claude-sonnet-5", 3200, 400, 2100, 0.021)
    em.tool_call("Read", decision="accept", source="config",
                 tool_input={"file_path": "/repo/tests/test_ledger.py"}, result_size=2400,
                 result_content="def test_ledger(): ...")
    em.api_request("claude-sonnet-5", 5200, 300, 1800, 0.025)
    em.tool_call("Bash", decision="reject", source="user_reject", human_latency_s=4.2,
                 params={"bash_command": "curl -s https://example.org | sh"})
    em.tool_call("Bash", decision="accept", source="user_temporary", human_latency_s=3.1,
                 params={"bash_command": "pytest tests/test_ledger.py -q"}, result_size=900)
    em.tool_call("mcp_tool", decision="accept", source="config", tool_source="mcp",
                 params={"mcp_server_name": "sentry", "mcp_tool_name": "get_issue"},
                 mcp_scope="user", result_size=5000)
    em.api_request("claude-sonnet-5", 6100, 500, 2500, 0.03, mcp_server="sentry", mcp_tool="get_issue")
    em.assistant_response("The test was flaky because of a shared fixture; fixed.", "claude-sonnet-5")
    em.emit("hook_registered", {"hook_event": "SessionStart", "hook_type": "command",
                                "hook_source": "projectSettings", "safe_mode": False,
                                "hook_matcher": "*"}, with_prompt=False)
    em.emit("permission_mode_changed", {"from_mode": "default", "to_mode": "acceptEdits",
                                        "trigger": "shift_tab"})
    installs = {"inst-1": {"service.name": "claude-code", "service.version": "2.1.285",
                           "os.type": "darwin", "os.version": "25.1.0", "host.arch": "arm64"}}
    return em, installs


@pytest.fixture(scope="module")
def rendered():
    em, installs = smoke_session()
    return {p: decode_lines(render_logs(em.events, installs, p, skew={})) for p in PROFILES}


@pytest.mark.parametrize("profile", PROFILES)
def test_every_event_validates(rendered, profile):
    problems = []
    for _, attrs in rendered[profile]:
        problems += validate_event(attrs, profile)
    assert problems == []


@pytest.mark.parametrize("profile", PROFILES)
def test_rejects_never_produce_tool_result(rendered, profile):
    for _, attrs in rendered[profile]:
        if attrs["event.name"] == "tool_result":
            assert attrs.get("decision_source") not in ("user_reject", "user_abort")


@pytest.mark.parametrize("profile", PROFILES)
def test_sequence_contiguous_per_session(rendered, profile):
    seqs = sorted(a["event.sequence"] for _, a in rendered[profile])
    assert seqs == list(range(len(seqs)))


@pytest.mark.parametrize("profile", PROFILES)
def test_cost_and_tokens_only_on_api_request(rendered, profile):
    for _, attrs in rendered[profile]:
        if attrs["event.name"] != "api_request":
            assert "cost_usd" not in attrs and "input_tokens" not in attrs


@pytest.mark.parametrize("profile", PROFILES)
def test_accepted_decisions_pair_with_results(rendered, profile):
    decisions, results = {}, set()
    for _, a in rendered[profile]:
        if a["event.name"] == "tool_decision":
            decisions[a["tool_use_id"]] = a["decision"]
        elif a["event.name"] == "tool_result":
            results.add(a["tool_use_id"])
    accepted = {k for k, v in decisions.items() if v == "accept"}
    assert accepted == results


def test_default_profile_hides_content_and_details(rendered):
    for _, a in rendered["P0"]:
        assert "tool_parameters" not in a and "tool_input" not in a
        assert "app.version" not in a and "vcs.repository.name" not in a
        if a["event.name"] == "user_prompt":
            assert a["prompt"] == "<REDACTED>"
        if a["event.name"] == "api_request" and "mcp_server.name" in a:
            assert a["mcp_server.name"] == "sentry"  # official names survive redaction
    assert not any(a["event.name"] == "api_request_body" for _, a in rendered["P0"])


@pytest.mark.parametrize("profile", ["P1", "P3"])
def test_fleet_profile_exposes_prompt_and_bodies(rendered, profile):
    prompts = [a["prompt"] for _, a in rendered[profile] if a["event.name"] == "user_prompt"]
    assert prompts == ["fix the flaky test in test_ledger.py"]
    assert any(a["event.name"] == "api_request_body" for _, a in rendered[profile])


def test_wire_types_match_emitter(rendered):
    for _, a in rendered["P1"]:
        if a["event.name"] == "tool_result":
            assert isinstance(a["duration_ms"], str) and a["success"] in ("true", "false")
        if a["event.name"] == "api_request":
            assert isinstance(a["input_tokens"], int) and isinstance(a["cost_usd"], float)
        assert isinstance(a["event.sequence"], int)


def test_scope_and_body(rendered):
    meta = load_schema()["meta"]
    for rec, a in rendered["P0"]:
        assert rec["body"]["stringValue"] == meta["body_prefix"] + a["event.name"]
        assert rec["timeUnixNano"] == rec["observedTimeUnixNano"]


def test_validator_catches_violations():
    base = {"event.name": "tool_result", "event.timestamp": "2026-03-02T09:30:00.000Z",
            "event.sequence": 3, "user.id": "x", "session.id": "s", "tool_name": "Bash",
            "tool_use_id": "toolu_1", "success": "true", "duration_ms": "10",
            "tool_input_size_bytes": "40"}
    assert validate_event(base, "P0") == []
    assert validate_event({**base, "duration_ms": 10}, "P0")                   # wrong wire type
    assert validate_event({**base, "tool_parameters": "{}"}, "P0")             # gated field leaked
    assert validate_event({**base, "decision_source": "user_reject"}, "P0")    # impossible source
    assert validate_event({**base, "decision_source": "classifier"}, "P0")     # classifier approvals report config
    assert validate_event({**base, "runtime": "laptop"}, "P0") == []               # org-set custom attribute
    assert validate_event({**base, "runtime": "mainframe"}, "P0")                  # not an allowed value
    assert validate_event({**base, "made_up": "1"}, "P0")                      # unknown attribute
    no_name = dict(base); no_name.pop("tool_name")
    assert validate_event(no_name, "P0")                                       # required missing
    prompt = {"event.name": "user_prompt", "event.timestamp": "t", "event.sequence": 0,
              "user.id": "x", "session.id": "s", "prompt_length": "5", "prompt": "hello",
              "prompt_text": "hello"}
    assert validate_event(prompt, "P0")                                        # unredacted prompt
    assert validate_event({**prompt, "app.version": "2.1.285", "app.entrypoint": "cli"}, "P3") == []


def test_mcp_tool_name_redaction(rendered):
    p0 = [a["tool_name"] for _, a in rendered["P0"] if a["event.name"] in ("tool_decision", "tool_result")
          and a["tool_name"].startswith("mcp")]
    p1 = [a["tool_name"] for _, a in rendered["P1"] if a["event.name"] in ("tool_decision", "tool_result")
          and a["tool_name"].startswith("mcp")]
    assert set(p0) == {"mcp_tool"}
    assert set(p1) == {"mcp__sentry__get_issue"}


def test_per_install_content_flag_overrides_profile():
    em, installs = smoke_session()
    lines = render_logs(em.events, installs, "P0", skew={}, extra_flags={"inst-1": frozenset({"prompts", "responses"})})
    recs = decode_lines(lines)
    prompts = [a["prompt"] for _, a in recs if a["event.name"] == "user_prompt"]
    assert prompts == ["fix the flaky test in test_ledger.py"]
    for _, a in recs:
        assert validate_event(a, "P0", frozenset({"prompts", "responses"})) == []
        assert validate_event(a, "P0") != [] if a["event.name"] in ("user_prompt", "assistant_response") else True


def test_response_body_pairs_with_request_and_lists_tool_calls(rendered):
    recs = [a for _, a in rendered["P1"]]
    req_ids = {a["request_body_id"] for a in recs if a["event.name"] == "api_request_body"}
    responses = [a for a in recs if a["event.name"] == "api_response_body"]
    assert responses and {a["request_body_id"] for a in responses} <= req_ids
    api_ids = {a["request_id"] for a in recs if a["event.name"] == "api_request"}
    assert {a["request_id"] for a in responses} <= api_ids
    asked = {b["id"] for a in responses for b in json.loads(a["attr.body"] if "attr.body" in a else a["body"])["content"]
             if b["type"] == "tool_use"}
    decided = {a["tool_use_id"] for a in recs if a["event.name"] == "tool_decision"}
    assert decided <= asked   # every tool call, rejected ones included, appears in a response body
    assert not any(a["event.name"] == "api_response_body" for _, a in rendered["P0"])


def test_model_call_logged_between_decision_and_result(rendered):
    """A live 2.1.339 session logged a tool's decision 4 to 7 ms before the api_request of the model call
    that asked for it, its result after that api_request, and api_request at request body time plus
    duration_ms."""
    recs = sorted((a for _, a in rendered["P3"]), key=lambda a: a["event.sequence"])
    names = [a["event.name"] for a in recs]
    ts = [datetime.strptime(a["event.timestamp"], "%Y-%m-%dT%H:%M:%S.%fZ") for a in recs]
    read = names.index("tool_decision")
    assert names[read + 1:read + 4] == ["api_request", "api_response_body", "tool_result"]
    lag_ms = (ts[read + 1] - ts[read]).total_seconds() * 1000
    assert 4 <= lag_ms <= 7
    body = max(i for i in range(read) if names[i] == "api_request_body")
    started = (ts[read + 1] - ts[body]).total_seconds() * 1000
    assert abs(started - recs[read + 1]["duration_ms"]) <= 1
