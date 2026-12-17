"""Render IR events into OTLP JSON for a telemetry profile.

Applies, in order: whole-event gates, per-process event.sequence numbering,
attribute gating, content redaction, name redaction for
non-official MCP servers / plugins / skills, wire-type coercion, per-install
clock skew, and 5-second export batching per install (one OTLP
ExportLogsServiceRequest per line, the way a collector file exporter writes).
"""

import calendar
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Tuple

from .emitter import IREvent, IRSpan
from .schema import coerce, event_attr_specs, load_schema, profile_flags

EXPORT_INTERVAL_S = 5

# Names Claude Code reports verbatim without OTEL_LOG_TOOL_DETAILS (built-in,
# official registry, official marketplace). Everything else is redacted.
OFFICIAL_MCP = {"github", "linear", "sentry", "notion", "atlassian", "slack", "context7"}
OFFICIAL_PLUGINS = {"commit-commands", "pr-review-toolkit", "security-guidance",
                    "feature-dev", "code-review"}
OFFICIAL_SKILLS = {"pdf", "docx", "xlsx", "pptx", "frontend-design", "simplify",
                   "code-review", "security-review"}

_NAME_REDACTION = {
    "mcp_server.name": (OFFICIAL_MCP, "custom"),
    "mcp_tool.name": (None, "custom"),       # official only if its server is official
    "plugin.name": (OFFICIAL_PLUGINS, "third-party"),
    "marketplace.name": ({"claude-plugins-official"}, "third-party"),
    "skill.name": (OFFICIAL_SKILLS, "custom_skill"),
}


def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def _nanos(t: datetime) -> str:
    """Epoch nanoseconds at millisecond precision, matching a JS Date-based emitter.
    Integer arithmetic only, so float rounding can't disagree with event.timestamp."""
    if t.tzinfo is not None:
        t = t.astimezone(timezone.utc).replace(tzinfo=None)
    seconds = calendar.timegm(t.timetuple())
    return str((seconds * 1000 + t.microsecond // 1000) * 1_000_000)


def otlp_value(v):
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}  # proto3 JSON encodes int64 as a string
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, list):
        return {"arrayValue": {"values": [otlp_value(x) for x in v]}}
    return {"stringValue": str(v)}


def otlp_attrs(d: Dict) -> List[Dict]:
    return [{"key": k, "value": otlp_value(v)} for k, v in d.items()]


def _redact_name(key: str, value, attrs: Dict, flags: frozenset):
    if "tool_details" in flags or key not in _NAME_REDACTION:
        return value
    official, replacement = _NAME_REDACTION[key]
    if key == "mcp_tool.name":
        return value if attrs.get("mcp_server.name") in OFFICIAL_MCP else replacement
    return value if value in official else replacement


def render_attrs(ev: IREvent, flags: frozenset, seq: int, skew_s: float) -> Dict:
    """`flags` is the effective flag set for this event's install."""
    schema = load_schema()
    specs = event_attr_specs(ev.name)
    redacted = schema["meta"]["redacted_value"]
    out = {}
    for key, value in ev.attrs.items():
        spec = specs.get(key)
        if spec is None:
            raise KeyError(f"{ev.name}: attribute {key!r} not in schema")
        if spec.get("gate") and spec["gate"] not in flags:
            continue
        if spec.get("redact") and spec["redact"] not in flags:
            value = redacted
        value = _redact_name(key, value, ev.attrs, flags)
        if key == "tool_name" and "tool_details" not in flags and str(value).startswith("mcp__"):
            value = "mcp_tool"
        out[key] = coerce(value, spec["type"])
    out["event.sequence"] = seq
    out["event.timestamp"] = _iso(ev.t + timedelta(seconds=skew_s))
    return out


def assign_sequences(events: Iterable[IREvent], flags: frozenset) -> List[Tuple[IREvent, int]]:
    """Number the events each process emits under this profile.

    Whole-event gates remove events before numbering (the process never emits
    them), so the numbers stay contiguous.
    """
    gates = load_schema().get("event_gates", {})
    by_process = defaultdict(list)
    for ev in events:
        gate = gates.get(ev.name)
        if gate and gate not in flags:
            continue
        by_process[ev.process_id].append(ev)
    numbered = []
    for evs in by_process.values():
        evs.sort(key=lambda e: e.order)
        for i, ev in enumerate(evs):
            numbered.append((ev, i))
    return numbered


def _resource_fn(installs):
    if callable(installs):
        return installs
    return lambda install_id, t: installs[install_id]


def render_logs(events: List[IREvent], installs, profile: str,
                skew: Dict[str, float], extra_flags: Dict[str, frozenset] = None) -> Iterable[str]:
    """Yield OTLP JSON lines. `installs` is either a dict of install_id to resource
    attributes or a function (install_id, datetime) -> resource attributes."""
    resource = _resource_fn(installs)
    flags = profile_flags(profile)
    extra_flags = extra_flags or {}
    scope = load_schema()["meta"]["scope_name"]
    prefix = load_schema()["meta"]["body_prefix"]

    batches = defaultdict(list)  # (install_id, window_start) -> records
    for ev, seq in assign_sequences(events, flags):
        skew_s = skew.get(ev.install_id, 0.0)
        attrs = render_attrs(ev, flags | extra_flags.get(ev.install_id, frozenset()), seq, skew_s)
        t = ev.t + timedelta(seconds=skew_s)
        record = {
            "timeUnixNano": _nanos(t),
            "observedTimeUnixNano": _nanos(t),
            "body": {"stringValue": prefix + ev.name},
            "attributes": otlp_attrs(attrs),
        }
        window = int(ev.t.replace(tzinfo=timezone.utc).timestamp() // EXPORT_INTERVAL_S)
        batches[(ev.install_id, window)].append(record)

    for (install_id, window) in sorted(batches, key=lambda k: (k[1], k[0])):
        res = resource(install_id, datetime.fromtimestamp(window * EXPORT_INTERVAL_S, tz=timezone.utc))
        yield json.dumps({
            "resourceLogs": [{
                "resource": {"attributes": otlp_attrs(res)},
                "scopeLogs": [{
                    "scope": {"name": scope, "version": res.get("service.version", "")},
                    "logRecords": batches[(install_id, window)],
                }],
            }],
        }, separators=(",", ":"))


def render_traces(spans: List[IRSpan], installs, profile: str) -> Iterable[str]:
    resource = _resource_fn(installs)
    flags = profile_flags(profile)
    if "traces" not in flags:
        return
    by_install = defaultdict(list)
    for sp in spans:
        attrs = dict(sp.attrs)
        attrs["span.type"] = sp.name
        by_install[sp.install_id].append({
            "traceId": sp.trace_id,
            "spanId": sp.span_id,
            **({"parentSpanId": sp.parent_span_id} if sp.parent_span_id else {}),
            "name": sp.name,
            "startTimeUnixNano": _nanos(sp.start),
            "endTimeUnixNano": _nanos(sp.end),
            "attributes": otlp_attrs(attrs),
        })
    for install_id, spans_out in by_install.items():
        yield json.dumps({
            "resourceSpans": [{
                "resource": {"attributes": otlp_attrs(resource(install_id, None))},
                "scopeSpans": [{"scope": {"name": "com.anthropic.claude_code.tracing"},
                                "spans": spans_out}],
            }],
        }, separators=(",", ":"))
