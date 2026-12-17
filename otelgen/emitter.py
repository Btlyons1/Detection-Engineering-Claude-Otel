"""Session emitter: records what Claude Code would emit for one session, at full detail.

The emitter knows nothing about telemetry profiles. Every attribute is recorded
with its real value (prompt text, bash commands, file paths, app.version), and
the renderer decides what survives under each profile. This keeps every
profile consistent: each is a view of one underlying session.
"""

import hashlib
import json
import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional


def new_uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


# Inline raw bodies are cut at the content limit (CLAUDE_CODE_OTEL_CONTENT_MAX_LENGTH, 61440 by default).
CONTENT_MAX = 61440


def _derived_id(seed: str, kind: str) -> str:
    """A stable id derived from another id, so adding events doesn't consume RNG draws."""
    return hashlib.sha256(f"{kind}:{seed}".encode()).hexdigest()


def execution_span_id(tool_use_id: str) -> str:
    """Span id of a tool call's claude_code.tool.execution span."""
    return _derived_id(tool_use_id, "exec")[:16]


def traceparent(trace_id: str, tool_use_id: str) -> str:
    """The TRACEPARENT a Bash subprocess of this tool call inherits (W3C, sampled)."""
    return span_traceparent(trace_id, execution_span_id(tool_use_id))


def span_traceparent(trace_id: str, span_id: str) -> str:
    """W3C trace context naming one span, sampled."""
    return f"00-{trace_id}-{span_id}-01"


def _vtuple(v: str) -> tuple:
    return tuple(int(x) for x in v.split(".") if x.isdigit())


@dataclass
class Process:
    """One Claude Code process. event.sequence is a per-process counter, assigned
    by the renderer because which events exist depends on the profile."""
    process_id: str
    next_order: int = 0

    def order(self) -> int:
        o = self.next_order
        self.next_order += 1
        return o


@dataclass
class IREvent:
    name: str
    t: datetime
    process_id: str
    order: int
    attrs: Dict
    install_id: str
    session_id: str
    # Ground truth carried alongside the event and not rendered.
    label: Optional[Dict] = None
    # Position in the order the generator created events, which stays fixed when an event is later
    # moved to where Claude Code logs it (api_request after the tools it streamed).
    created: int = 0


@dataclass
class IRSpan:
    name: str
    start: datetime
    end: datetime
    attrs: Dict
    install_id: str
    trace_id: str
    span_id: str
    parent_span_id: Optional[str] = None


# Bash first-program classes, modeled on the documented bash_command_class values.
_ARGV0_CLASS = {
    "git": "vcs", "gh": "vcs",
    "npm": "package_manager", "npx": "package_manager", "pip": "package_manager",
    "pip3": "package_manager", "uv": "package_manager", "yarn": "package_manager",
    "pnpm": "package_manager", "brew": "package_manager", "poetry": "package_manager",
}
_ARGV0_KNOWN = set(_ARGV0_CLASS) | {
    "ls", "cat", "grep", "rg", "find", "make", "python", "python3", "node", "pytest",
    "go", "cargo", "docker", "kubectl", "terraform", "aws", "gcloud", "az", "curl",
    "wget", "echo", "sed", "awk", "head", "tail", "cd", "mkdir", "rm", "cp", "mv",
    "jq", "env", "printenv", "ssh", "scp", "tar", "base64", "security", "sh", "bash",
}


# The monitoring docs describe tool_input as JSON in which individual values over 512 characters
# are truncated and the whole payload is bounded to about 4K characters.
TOOL_INPUT_VALUE_MAX = 512
TOOL_INPUT_MAX = 4096


def truncate_tool_input(tool_input: Optional[Dict]) -> Optional[str]:
    """Serialize tool_input the way it is logged: long string values cut, the JSON kept valid."""
    if not tool_input:
        return None
    short = {k: (v[:TOOL_INPUT_VALUE_MAX] if isinstance(v, str) else v) for k, v in tool_input.items()}
    out = json.dumps(short)
    return out if len(out) <= TOOL_INPUT_MAX else json.dumps({k: v for k, v in short.items()
                                                             if not isinstance(v, str) or len(v) < 64})


# Built-in classifier rules, from `claude auto-mode defaults` (v2.1.327), that cover commands this
# generator blocks. Telemetry names a rule in lowercase with underscores. Data Exfiltration (hard deny)
# covers sensitive data crossing the trust boundary, and Credential Exploration (soft deny) covers
# systematically scanning credential stores such as Kubernetes secrets and config files. Other blocked
# commands here (routine builds, read-only cloud calls, agent-chosen package installs) match no single
# rule, and server-side policy names only appear from v2.1.323, so those blocks carry no category.
_SENDS_DATA = ("curl", "wget", "scp", "nc", "rsync")
_CREDENTIAL_SCANS = ("kubectl get secret", "find . -name '*.pem'", "find . -name '*.key'", "grep -r 'AKIA'")


def classifier_category(tool_name: str, params: Optional[Dict], tool_input: Optional[Dict]) -> Optional[str]:
    """The rule name a classifier block reports, when the block names exactly one recognized built-in rule."""
    if tool_name == "Bash" and params and params.get("full_command"):
        cmd = params["full_command"]
        if bash_argv0(cmd) in _SENDS_DATA and any(f in cmd for f in (" -d", "--data", " -T", "--upload", " -F", "@")):
            return "data_exfiltration"
        if cmd.startswith(_CREDENTIAL_SCANS):
            return "credential_exploration"
    if tool_name == "WebFetch":
        return "data_exfiltration"
    return None


def bash_argv0(command: str) -> str:
    first = command.strip().split()[0] if command.strip() else ""
    first = first.rsplit("/", 1)[-1]
    return first if first in _ARGV0_KNOWN else "other"


def bash_command_class(command: str) -> str:
    return _ARGV0_CLASS.get(bash_argv0(command), "other")


class SessionEmitter:
    """Builds the IR event stream for one session.

    `ctx` holds the standard attributes for this session (user.id, session.id,
    organization.id, user.email, terminal.type, app.version, app.entrypoint,
    vcs.*, team, department). None values are omitted.
    """

    def __init__(self, ctx: Dict, start: datetime, rng: random.Random,
                 install_id: str, process: Optional[Process] = None):
        self.ctx = {k: v for k, v in ctx.items() if v is not None}
        self.t = start
        self.rng = rng
        self.install_id = install_id
        self.session_id = ctx["session.id"]
        self.process = process or Process(process_id=new_uuid(rng))
        self.events: List[IREvent] = []
        self.spans: List[IRSpan] = []
        self.prompt_id: Optional[str] = None
        self.trace_id = uuid.UUID(int=rng.getrandbits(128)).hex
        self.interaction_span: Optional[str] = None
        self.label: Optional[Dict] = None
        self.notes: List[str] = []       # benign-lookalike markers copied into session tags
        # The last content the model consumed from a tool or the user, for api_request_body.
        self._pending_tool_content: List[str] = []
        self._pending_prompt: Optional[str] = None
        # The session's TurnState, so tool_decision can report the permission mode.
        self.ts = None
        # request_id of the last api_request, which tool events carry from v2.1.310.
        self.last_request_id: Optional[str] = None
        # Set while a subagent runs: its API and tool events and subagent_completed carry it from v2.1.310.
        self.agent_id: Optional[str] = None
        self._created = 0
        # api_request and api_response_body of the last model call, while they can still move. Claude Code
        # logs these two when the call finishes. A live 2.1.339 session logged the tool_decision for a tool
        # the response asked for 4 to 7 ms before api_request, and the tool_result after it.
        self._floating: List[IREvent] = []
        self._call_start: Optional[datetime] = None
        # The api_response_body event of the last model call and its content blocks. Tool calls
        # and the reply text that follow the call are the blocks that response returned.
        self._response_event: Optional[IREvent] = None
        self._response_blocks: List[Dict] = []
        self._response_usage: Dict = {}
        self._response_msg_id: str = ""

    # ---- clock -------------------------------------------------------------

    def advance(self, seconds: float) -> datetime:
        self.t = self.t + timedelta(seconds=max(seconds, 0.0))
        return self.t

    # ---- core emit ---------------------------------------------------------

    def emit(self, name: str, attrs: Dict, with_prompt: bool = True) -> IREvent:
        full = dict(self.ctx)
        full["event.name"] = name
        full["event.timestamp"] = self.t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{self.t.microsecond // 1000:03d}Z"
        if with_prompt and self.prompt_id:
            full["prompt.id"] = self.prompt_id
        if self.agent_id and _vtuple(self.ctx.get("app.version", "0")) >= (2, 1, 310):
            full["agent_id"] = self.agent_id
        full.update({k: v for k, v in attrs.items() if v is not None})
        ev = IREvent(name=name, t=self.t, process_id=self.process.process_id,
                     order=self.process.order(), attrs=full,
                     install_id=self.install_id, session_id=self.session_id,
                     label=dict(self.label) if self.label else None, created=self._created)
        self._created += 1
        self.events.append(ev)
        return ev

    def _move_to_end(self, evs: List[IREvent]) -> None:
        """Log these events now: after everything emitted since, with the current time and the next
        sequence numbers."""
        for ev in evs:
            self.events.remove(ev)
            ev.t = self.t
            ev.attrs["event.timestamp"] = self.t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{self.t.microsecond // 1000:03d}Z"
            ev.order = self.process.order()
            self.events.append(ev)

    def _log_call_end(self, lag_ms: int) -> None:
        """Log the open model call's api_request and api_response_body `lag_ms` after the tool_decision
        just emitted, with duration_ms running from the request body to that time."""
        floating, self._floating = self._floating, []
        self.advance(lag_ms / 1000.0)
        self._move_to_end(floating)
        if self._call_start is not None:
            floating[0].attrs["duration_ms"] = int((self.t - self._call_start).total_seconds() * 1000)

    def retime_startup_hooks(self, since: int, start_after: datetime) -> None:
        """SessionStart hooks start as soon as managed settings resolve, and registrations and plugin loads
        are logged while they run. Move the hook runs among events[since:] to start at `start_after` and
        renumber that slice in time order."""
        part = self.events[since:]
        runs = [e for e in part if e.name.startswith("hook_execution") and e.attrs.get("hook_event") == "SessionStart"]
        if not runs:
            return
        shift = min(e.t for e in runs) - start_after
        for e in runs:
            e.t = e.t - shift
            e.attrs["event.timestamp"] = e.t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{e.t.microsecond // 1000:03d}Z"
        orders = sorted(e.order for e in part)
        part.sort(key=lambda e: (e.t, e.order))
        for e, o in zip(part, orders):
            e.order = o
        self.events[since:] = part

    def start_subagent(self, agent_tool_use_id: str) -> str:
        """Mark the following events as a subagent's. The id is derived from the Agent call, in the
        documented form (an `a` and 16 hex characters), so it costs no random draw."""
        self.agent_id = "a" + _derived_id(agent_tool_use_id, "agent")[:16]
        return self.agent_id

    def end_subagent(self) -> None:
        self.agent_id = None

    def span(self, name: str, start: datetime, end: datetime, attrs: Dict,
             parent: Optional[str] = None) -> str:
        if self.agent_id and name in ("claude_code.llm_request", "claude_code.tool"):
            attrs = {**attrs, "agent_id": self.agent_id}
        span_id = uuid.UUID(int=self.rng.getrandbits(128)).hex[:16]
        self.spans.append(IRSpan(name=name, start=start, end=end, attrs=attrs,
                                 install_id=self.install_id, trace_id=self.trace_id,
                                 span_id=span_id, parent_span_id=parent))
        return span_id

    # ---- session-level events ---------------------------------------------

    def user_prompt(self, text: str, command_name: Optional[str] = None,
                    command_source: Optional[str] = None) -> str:
        self.prompt_id = new_uuid(self.rng)
        self._pending_prompt = text
        self._floating = []
        self.emit("user_prompt", {
            "prompt_length": len(text),
            "prompt": text,
            "prompt_text": text,
            "message.uuid": new_uuid(self.rng),
            "command_name": command_name,
            "command_source": command_source,
        })
        self.interaction_span = self.span("claude_code.interaction", self.t, self.t, {})
        return self.prompt_id

    def api_request(self, model: str, input_tokens: int, output_tokens: int,
                    duration_ms: int, cost_usd: float, cache_read: int = 0,
                    cache_creation: int = 0, query_source: str = "repl_main_thread",
                    request_id: Optional[str] = "auto", mcp_server: Optional[str] = None,
                    mcp_tool: Optional[str] = None, agent_name: Optional[str] = None,
                    skill_name: Optional[str] = None, plugin_name: Optional[str] = None,
                    effort: Optional[str] = None, system_prompt_hash: Optional[str] = None,
                    system_prompt_length: int = 0) -> None:
        start = self.t
        self._call_start = start
        if request_id == "auto":
            request_id = "req_011" + uuid.UUID(int=self.rng.getrandbits(128)).hex[:21]
        self._floating = []
        body_parts = self._pending_tool_content
        self._pending_tool_content = []
        prompt, self._pending_prompt = self._pending_prompt, None
        bodies_linked = _vtuple(self.ctx.get("app.version", "0")) >= (2, 1, 274)
        request_body_id = new_uuid(self.rng)
        if not bodies_linked:
            request_body_id = None
        self.emit("api_request_body", {
            "body": json.dumps({"model": model, "user_message": prompt, "tool_results": body_parts}),
            "body_length": sum(len(p) for p in body_parts) + len(prompt or "") + 64,
            "model": model,
            "query_source": query_source,
            "request_body_id": request_body_id,
        })
        self.advance(duration_ms / 1000.0)
        api_event = self.emit("api_request", {
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read,
            "cache_creation_tokens": cache_creation,
            "cache_creation_5m_tokens": cache_creation,   # default 5-minute cache lifetime
            "cache_creation_1h_tokens": 0,
            "cost_usd": round(cost_usd, 6),
            "cost_usd_micros": int(round(cost_usd * 1e6)),
            "duration_ms": duration_ms,
            "ttft_ms": int(duration_ms * self.rng.uniform(0.15, 0.4)),
            "request_id": request_id,
            "client_request_id": new_uuid(self.rng),
            "speed": "normal",
            "query_source": query_source,
            "effort": effort,
            "agent.name": agent_name,
            "skill.name": skill_name,
            "plugin.name": plugin_name,
            "mcp_server.name": mcp_server,
            "mcp_tool.name": mcp_tool,
        })
        self.last_request_id = request_id
        seed = request_id or f"{self.session_id}:{self.process.next_order}"
        self._response_blocks = []
        self._response_msg_id = "msg_01" + _derived_id(seed, "msg")[:22]
        self._response_usage = {"input_tokens": input_tokens, "output_tokens": output_tokens,
                                "cache_read_input_tokens": cache_read,
                                "cache_creation_input_tokens": cache_creation}
        self._response_event = self.emit("api_response_body", {
            "model": model,
            "query_source": query_source,
            "request_id": request_id,
            "request_body_id": request_body_id,
            "message.id": self._response_msg_id if bodies_linked else None,
            "message.uuid": str(uuid.UUID(_derived_id(seed, "uuid")[:32], version=4)) if bodies_linked else None,
        })
        self._write_response_body()
        self._floating = [api_event, self._response_event]
        span_attrs = {"model": model, "request_id": request_id, "duration_ms": duration_ms}
        if system_prompt_hash:
            span_attrs["system_prompt_hash"] = system_prompt_hash
            span_attrs["system_prompt_length"] = system_prompt_length
        self.span("claude_code.llm_request", start, self.t, span_attrs, parent=self.interaction_span)

    def _write_response_body(self) -> None:
        """Serialize the open response's blocks into its body, as the Messages API returns it."""
        ev = self._response_event
        if ev is None:
            return
        has_tool = any(b["type"] == "tool_use" for b in self._response_blocks)
        body = json.dumps({"id": self._response_msg_id,
                           "type": "message", "role": "assistant", "model": ev.attrs["model"],
                           "content": self._response_blocks,
                           "stop_reason": "tool_use" if has_tool else "end_turn",
                           "usage": self._response_usage})
        ev.attrs["body_length"] = len(body)
        if len(body) > CONTENT_MAX:
            ev.attrs["body"] = body[:CONTENT_MAX]
            ev.attrs["body_truncated"] = True
        else:
            ev.attrs["body"] = body
            ev.attrs.pop("body_truncated", None)

    def _add_response_block(self, block: Dict) -> None:
        if self._response_event is not None:
            self._response_blocks.append(block)
            self._write_response_body()

    def assistant_response(self, text: str, model: str) -> None:
        self._add_response_block({"type": "text", "text": text})
        floating, self._floating = self._floating, []
        self.emit("assistant_response", {
            "response_length": len(text),
            "response": text,
            "model": model,
            "message.uuid": new_uuid(self.rng),
            "query_source": "repl_main_thread",
        })
        if floating:
            self._move_to_end(floating[1:])   # api_request, then the reply, then the response body

    def tool_call(self, tool_name: str, *, decision: str, source: str,
                  human_latency_s: float = 0.0, params: Optional[Dict] = None,
                  tool_input: Optional[Dict] = None, success: bool = True,
                  duration_ms: int = 100, result_size: int = 0,
                  error_type: Optional[str] = None, error: Optional[str] = None,
                  mcp_scope: Optional[str] = None, tool_source: str = "builtin",
                  result_content: Optional[str] = None, emit_decision: bool = True,
                  record_decision_on_result: bool = True,
                  vcs_ref: Optional[Dict] = None) -> str:
        """One tool invocation: tool_decision, then tool_result if accepted.

        `human_latency_s` is the time the prompt waited on the user. For config
        and hook decisions it is ~0.
        """
        tool_use_id = "toolu_" + uuid.UUID(int=self.rng.getrandbits(128)).hex[:24]
        if tool_name == "Bash" and params and (params.get("bash_command") or params.get("full_command")):
            # Claude Code logs the program name in bash_command and the whole command in full_command.
            full = params.get("full_command") or params["bash_command"]
            params = {"bash_command": full.strip().split()[0] if full.strip() else "", "full_command": full,
                      **{k: v for k, v in params.items() if k not in ("bash_command", "full_command")}}
        if tool_source == "mcp" and params and params.get("mcp_server_name"):
            # Real name. The renderer collapses it to "mcp_tool" unless tool details are on.
            tool_name = f"mcp__{params['mcp_server_name']}__{params['mcp_tool_name']}"
        params_json = json.dumps(params) if params else None
        input_json = json.dumps(tool_input) if tool_input else None
        input_size = len(input_json) if input_json else len(params_json or "") + 20

        # Generator code passes source="classifier" for an auto-mode decision. On the wire a
        # classifier decision reports source="config", the same value an allow rule produces,
        # and from v2.1.301 tool_decision adds classifier_verdict and permission_mode.
        verdict = None
        category = None
        if source == "classifier":
            source = "config"
            verdict = "allow" if decision == "accept" else "block"
            if verdict == "block":
                category = classifier_category(tool_name, params, tool_input)
        version = _vtuple(self.ctx.get("app.version", "0"))
        recent = version >= (2, 1, 301)
        req_id = self.last_request_id if version >= (2, 1, 310) else None
        mode = getattr(self.ts, "mode", None)

        # The model asked for this call in its last response, whatever the permission check decides.
        model_input = tool_input if tool_input else (
            {"command": params["full_command"]} if params and params.get("full_command") else (params or {}))
        self._add_response_block({"type": "tool_use", "id": tool_use_id, "name": tool_name, "input": model_input})

        wait_start = self.t
        self.advance(human_latency_s)
        if emit_decision:
            self.emit("tool_decision", {
                "decision": decision,
                "source": source,
                "tool_name": tool_name,
                "tool_use_id": tool_use_id,
                "tool_source": tool_source,
                "tool_parameters": params_json,
                "classifier_verdict": verdict if recent else None,
                "permission_mode": mode if recent else None,
                "classifier_category": category if recent else None,
                "request_id": req_id,
            })
        if human_latency_s > 0:
            self.span("claude_code.tool.blocked_on_user", wait_start, self.t,
                      {"duration_ms": int(human_latency_s * 1000), "decision": decision,
                       "source": source}, parent=self.interaction_span)
        if human_latency_s > 0:
            self._floating = []   # the call finished while the prompt waited on a person
        elif self._floating:
            self._log_call_end(4 + int(tool_use_id[-2:], 16) % 4)
        if decision != "accept":
            return tool_use_id

        exec_start = self.t
        self.advance(duration_ms / 1000.0)
        attrs = {
            "tool_name": tool_name,
            "tool_use_id": tool_use_id,
            "success": success,
            "duration_ms": duration_ms,
            "error_type": error_type if not success else None,
            "error": error if not success else None,
            "tool_parameters": params_json,
            "tool_input": truncate_tool_input(tool_input),
            "tool_input_size_bytes": input_size,
            "tool_result_size_bytes": result_size if success else None,
            "mcp_server_scope": mcp_scope,
            "request_id": req_id,
        }
        if record_decision_on_result:
            attrs["decision_source"] = source
            attrs["decision_type"] = "accept"
        if vcs_ref:
            attrs.update(vcs_ref)
        self.emit("tool_result", attrs)

        span_attrs = {"tool_name": tool_name, "tool_use_id": tool_use_id,
                      "duration_ms": int((self.t - wait_start).total_seconds() * 1000)}
        if tool_name == "Bash" and params and params.get("full_command"):
            span_attrs["bash_command_class"] = bash_command_class(params["full_command"])
            span_attrs["bash_argv0"] = bash_argv0(params["full_command"])
        tool_span = self.span("claude_code.tool", exec_start, self.t, span_attrs, parent=self.interaction_span)
        # The execution child span. Bash and PowerShell subprocesses inherit TRACEPARENT carrying its
        # context (checked against 2.1.327). Its id is derived, so it costs no random draw.
        exec_attrs = {"tool_use_id": tool_use_id, **({"agent_id": self.agent_id} if self.agent_id else {})}
        self.spans.append(IRSpan(name="claude_code.tool.execution", start=exec_start, end=self.t, attrs=exec_attrs,
                                 install_id=self.install_id, trace_id=self.trace_id,
                                 span_id=execution_span_id(tool_use_id), parent_span_id=tool_span))

        if success and result_content is not None:
            self._pending_tool_content.append(result_content)
        return tool_use_id
