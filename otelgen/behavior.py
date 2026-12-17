"""Normal (benign) session behavior for every persona, including the misconfiguration layer.

A session is: startup events (managed settings, hook and plugin registration,
MCP connections, retention sweep, SessionStart hooks), then turns. Each turn is
a user prompt, a loop of model calls and tool calls with permission decisions,
and a final response. Permission decisions follow Claude Code's documented
semantics: safe reads and allow rules are `config`, "don't ask again" is
`user_permanent` at the moment of the grant and `config` afterwards, and
prompted calls are `user_temporary` / `user_reject` / `user_abort` with a
human wait time.
"""

import hashlib
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple

from . import content
from .emitter import SessionEmitter, new_uuid
from .population import (FLEET_NEW, GITHUB_OWNER, GUARDRAIL_BREAK_DAY, GUARDRAIL_TEAMS,
                         HOOK_ROLLOUT, Install, Org, User, WINDOW_DAYS, day_date, managed_policy,
                         policy_digest, redact_policy, workday)

MODEL = "claude-sonnet-5"
MODEL_BIG = "claude-opus-5"
READ_TOOLS = {"Read", "Grep", "Glob", "TodoWrite", "WebSearch"}
RISKY_PREFIXES = ("curl", "aws", "gcloud", "kubectl", "terraform", "npm install", "pip install", "docker")
# Where the classifier in auto mode says no. Network and credential-class commands are blocked far
# more often than ordinary ones.
CLASSIFIER_BLOCK_RISKY = 0.10
CLASSIFIER_BLOCK_OTHER = 0.01
# Bypass mode and unsandboxed commands are routine in disposable remote workspaces and sandboxed
# containers (the acceptable case), and a laptop is where they become a finding.
REMOTE_BYPASS_LAUNCH = {"devbox": 0.22, "container": 0.15}
UNSANDBOXED_RISKY = {"laptop": 0.015, "devbox": 0.12, "container": 0.0}
EDIT_TOOLS = {"Edit", "Write", "NotebookEdit"}

SESSIONS_PER_DAY = {
    "standard_dev": 2.2, "frontend_dev": 2.4, "data_scientist": 2.0, "platform_engineer": 2.6,
    "security_engineer": 1.8, "power_user": 3.4, "ci_automation": 6.0,
}
PROMPTS_PER_SESSION = {
    "standard_dev": 3.0, "frontend_dev": 3.0, "data_scientist": 3.5, "platform_engineer": 3.0,
    "security_engineer": 2.5, "power_user": 4.5, "ci_automation": 1.0,
}


def vtuple(v: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


@dataclass
class UserState:
    granted: Set[str] = field(default_factory=set)      # Bash prefixes granted "don't ask again"
    swept: Set[Tuple[str, int]] = field(default_factory=set)  # (install_id, day) retention sweeps
    personal_uuid: Optional[str] = None
    opted_in_auto: bool = False                          # emitted the auto-mode opt-in transition


@dataclass
class SessionRecord:
    emitter: SessionEmitter
    user: str
    persona: str
    install_id: str
    day: int
    repo: Optional[str]
    is_attack: bool = False
    attack: Optional[Dict] = None
    tags: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def human_latency(user: User, rng: random.Random) -> float:
    if user.misconfig.get("scripted_approvals"):
        return max(0.12, rng.gauss(0.22, 0.025))
    if user.misconfig.get("approval_fatigue"):
        return rng.lognormvariate(math.log(1.4 * user.approval_speed), 0.35)
    return rng.lognormvariate(math.log(3.5 * user.approval_speed), 0.6)


def session_start(user: User, day: int, rng: random.Random) -> datetime:
    """A local working-hours start time converted to UTC."""
    d = day_date(day)
    if user.persona == "platform_engineer" and rng.random() < 0.06:
        local_h = rng.uniform(0, 6)  # on-call
    else:
        local_h = rng.choice([rng.uniform(9, 12), rng.uniform(13, 18), rng.uniform(13, 18)])
        local_h = min(max(local_h + user.shift_h, 0.5), 23.5)
    local = datetime(d.year, d.month, d.day) + timedelta(hours=local_h)
    return local - timedelta(hours=user.tz_offset_h)


def build_ctx(org: Org, user: User, inst: Install, day: int, repo: Optional[str],
              session_id: str, state: UserState, rng: random.Random,
              entrypoint: Optional[str] = None, personal: bool = False) -> Dict:
    version = inst.version_on(day)
    if entrypoint is None:
        entrypoint = "claude-vscode" if inst.terminal_type == "vscode" else "cli"
    ctx = {
        "user.id": inst.user_id,
        "session.id": session_id,
        "organization.id": None if personal else org.org_id,
        "user.account_uuid": (state.personal_uuid if personal else user.account_uuid),
        "user.account_id": None if personal else user.account_id,
        "user.email": f"{user.handle}@example.net" if personal else user.email,
        "terminal.type": inst.terminal_type,
        "app.version": version,
        "app.entrypoint": entrypoint,
        # Seen on every event in Claude Code 2.1.327 telemetry, though not in the docs. custom_base_url is
        # true when ANTHROPIC_BASE_URL points at a host other than Anthropic's.
        "anthropic.provider": "firstParty",
        "anthropic.custom_base_url": False,
        "anthropic.plan": "pro" if personal else "enterprise",
    }
    # Org-set OTEL_RESOURCE_ATTRIBUTES, written per machine by deployment tooling, including the
    # resolved hostname (Claude Code doesn't expand $(hostname)).
    custom = {"username": user.handle, "team": user.team, "department": "engineering",
              "runtime": inst.runtime, "host.name": hostname(user, inst)}
    if not inst.custom_attrs:
        inst.custom_attrs = dict(custom)
    ctx.update(inst.custom_attrs)
    # OTEL_METRICS_INCLUDE_REPOSITORY requires v2.1.269+.
    if repo and vtuple(version) >= (2, 1, 269):
        ctx.update({"vcs.repository.url.full": f"https://github.com/{GITHUB_OWNER}/{repo}",
                    "vcs.owner.name": GITHUB_OWNER, "vcs.repository.name": repo,
                    "vcs.provider.name": "github"})
    return ctx


def plugin_hash(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()[:16]


# The prompt the model writes for a WebFetch call, which Claude Code logs in tool_input next to the URL. A
# simple fetch in a live 2.1.339 session logged 180 bytes of input. Chosen from the URL, so it costs no draw.
DOCS_FETCH_PROMPTS = [
    "Summarize the section on configuring retries and timeouts, including any default values.",
    "What does this page say about the function signature and return value? Include any examples.",
    "Extract the steps for setting up authentication and list any required environment variables.",
    "Find the part that explains how resource limits are applied and quote the relevant example.",
    "List the breaking changes mentioned for the latest version and how to migrate existing code.",
    "Explain how pagination works for this API and what each response field means.",
    "What are the accepted values for this option, and which one is the default?",
    "Find the recommended way to handle errors here and show the example code.",
]


def fetch_prompt(url: str, prompts: List[str] = DOCS_FETCH_PROMPTS) -> str:
    return prompts[int(hashlib.sha256(url.encode()).hexdigest(), 16) % len(prompts)]


def run_hook(em: SessionEmitter, hook_event: str, matcher: str, *, managed_only: bool = False,
             duration_ms: int = 120, stdout_chars: int = 0, additional_context_chars: int = 0,
             initial_user_message_chars: int = 0, blocking: int = 0, errors: int = 0,
             with_prompt: bool = True) -> None:
    src = "policySettings" if managed_only else "merged"
    name = f"{hook_event}:{matcher}"
    em.emit("hook_execution_start", {
        "hook_event": hook_event, "hook_name": name, "num_hooks": 1,
        "managed_only": managed_only, "hook_source": src, "safe_mode": False,
    }, with_prompt=with_prompt)
    em.advance(duration_ms / 1000.0)
    em.emit("hook_execution_complete", {
        "hook_event": hook_event, "hook_name": name, "num_hooks": 1,
        "num_success": 0 if (blocking or errors) else 1, "num_blocking": blocking,
        "num_non_blocking_error": errors, "num_cancelled": 0, "total_duration_ms": duration_ms,
        "stdout_chars": stdout_chars, "additional_context_chars": additional_context_chars,
        "system_message_chars": 0, "initial_user_message_chars": initial_user_message_chars,
        "num_outputs_persisted": 0, "managed_only": managed_only, "hook_source": src,
        "safe_mode": False,
    }, with_prompt=with_prompt)


# --------------------------------------------------------------------------
# session startup
# --------------------------------------------------------------------------

def sweep_counters(key: str, transcripts: int, companions: int) -> Dict:
    """The counters a complete retention_sweep reports beyond period_days.

    session_files_deleted counts transcripts plus their companion files, and
    artifacts_deleted is a floor over every data directory, so neither can be
    below the transcript count. The fresh-file count comes from a separate RNG
    keyed on the install and day so the main stream keeps its draws.
    """
    session_files = transcripts + companions
    side = random.Random("sweep-" + key)
    return {"transcripts_deleted": transcripts, "session_files_deleted": session_files,
            "transcripts_exempted_desktop": 0, "artifacts_deleted": session_files + side.randint(0, 4),
            "files_retained_fresh": side.randint(20, 400), "files_past_cutoff": 0, "error_count": 0}


def startup(em: SessionEmitter, org: Org, user: User, inst: Install, day: int,
            repo: Optional[str], state: UserState, rng: random.Random,
            extra_project_hooks: Optional[List[Dict]] = None) -> None:
    since = len(em.events)
    # managed_settings_resolved exists from v2.1.274. The digest and redacted copy are sent only with
    # OTEL_LOG_MANAGED_SETTINGS=1 (the renderer gates them). Each machine's policy carries its own
    # OTEL_RESOURCE_ATTRIBUTES, so every machine reports its own digest.
    policy = managed_policy(inst)
    if vtuple(inst.version_on(day)) >= (2, 1, 274):
        em.emit("managed_settings_resolved", {
            "managed_settings.trigger": "startup",
            "managed_settings.sources": ["file"] if policy else [],
            "managed_settings.source_behavior": "first-wins",
            "managed_settings.helper.state": "none",
            "managed_settings.helper.applied": "none",
            "managed_settings.settings": redact_policy(policy) if policy else None,
            "managed_settings.settings_truncated": False if policy else None,
            "managed_settings.resolved_sha256": policy_digest(policy) if policy else None}, with_prompt=False)
    em.advance(rng.uniform(0.05, 0.2))

    for h in org.policy_hooks:
        em.emit("hook_registered", {"hook_event": h["hook_event"], "hook_type": h["hook_type"],
                                    "hook_source": "policySettings", "safe_mode": False,
                                    "hook_matcher": h["matcher"]}, with_prompt=False)
    project_hooks = list(org.repos[repo].project_hooks) if repo else []
    if repo in HOOK_ROLLOUT["repos"] and day >= HOOK_ROLLOUT["day"]:
        project_hooks.append(HOOK_ROLLOUT["hook"])   # benign org-wide hook rollout
    project_hooks += extra_project_hooks or []
    for h in project_hooks:
        em.emit("hook_registered", {"hook_event": h["hook_event"], "hook_type": h["hook_type"],
                                    "hook_source": "projectSettings", "safe_mode": False,
                                    "hook_matcher": h["matcher"]}, with_prompt=False)
    for p in user.plugins:
        if p["has_hooks"]:
            em.emit("hook_registered", {"hook_event": "PostToolUse", "hook_type": "command",
                                        "hook_source": "pluginHook", "safe_mode": False,
                                        "hook_matcher": "Edit|Write", "plugin.name": p["name"],
                                        "plugin_id_hash": plugin_hash(p["name"])}, with_prompt=False)
        official = p["scope"] == "official"
        em.emit("plugin_loaded", {
            "plugin.name": p["name"],
            "marketplace.name": "claude-plugins-official" if official else "community-hub",
            "plugin.version": "1.%d.0" % rng.randint(0, 9), "plugin.scope": p["scope"],
            "enabled_via": "user-install", "plugin_id_hash": plugin_hash(p["name"]),
            "has_hooks": p["has_hooks"], "has_mcp": p["has_mcp"], "host_owned_mcp": False,
            "skill_path_count": rng.randint(0, 2), "command_path_count": rng.randint(0, 3),
            "agent_path_count": 0, "safe_mode": False,
        }, with_prompt=False)

    servers = list(user.mcp_servers)
    if repo:
        servers += [{"name": n, "scope": "project", "transport": "stdio"} for n in org.repos[repo].project_mcp]
    for s in servers:
        failed = rng.random() < 0.03
        em.emit("mcp_server_connection", {
            "status": "failed" if failed else "connected", "transport_type": s["transport"],
            "server_scope": s["scope"], "duration_ms": int(rng.uniform(80, 1500)),
            "is_plugin": False, "server_name": s["name"],
            "error_code": "ECONNREFUSED" if failed else None,
        }, with_prompt=False)

    if (inst.install_id, day) not in state.swept:
        state.swept.add((inst.install_id, day))
        transcripts = rng.randint(5, 25) if inst.retention_days < 7 else rng.randint(0, 2)
        companions = rng.randint(0, 3)
        em.emit("retention_sweep", {
            "result": "complete", "period_days": inst.retention_days,
            "used_default": inst.retention_days == 30,
            **sweep_counters(f"{inst.install_id}-{day}", transcripts, companions),
        }, with_prompt=False)

    for h in project_hooks:
        if h["hook_event"] == "SessionStart":
            ctx_chars = h.get("additional_context_chars", rng.randint(80, 220))
            run_hook(em, "SessionStart", h["matcher"], duration_ms=h.get("duration_ms", int(rng.uniform(90, 400))),
                     stdout_chars=ctx_chars, additional_context_chars=ctx_chars,
                     initial_user_message_chars=h.get("initial_user_message_chars", 0),
                     with_prompt=False)
    if len(em.events) > since:
        em.retime_startup_hooks(since, em.events[since].t + timedelta(milliseconds=5))


# --------------------------------------------------------------------------
# turns and tools
# --------------------------------------------------------------------------

@dataclass
class TurnState:
    mode: str = "default"
    edits_granted: bool = False
    context_tokens: int = 9000
    model: str = MODEL
    fetch_domains: Set[str] = field(default_factory=set)
    mcp_allowed: Set[str] = field(default_factory=set)


def hostname(user: User, inst: Install) -> str:
    """The machine name deployment tooling writes into host.name, derived from the install so no
    random draw is spent on it."""
    short = inst.install_id.replace("-", "")[:6]
    if inst.kind == "laptop":
        return f"{user.handle.split('.')[0]}-{'mbp' if inst.os_type == 'darwin' else 'lt'}-{short}"
    return {"devbox": "ws", "container": "devcontainer", "ci_runner": "ci-runner"}.get(inst.kind, inst.kind) + f"-{short}"


def model_call(em: SessionEmitter, ts: TurnState, rng: random.Random, out_tokens: Optional[int] = None,
               **kwargs) -> None:
    # Transient overload, retried.
    if rng.random() < 0.015:
        em.emit("api_error", {"model": ts.model, "error": "Overloaded", "status_code": 529,
                              "duration_ms": int(rng.uniform(200, 900)), "attempt": 1,
                              "client_request_id": new_uuid(rng), "speed": "normal",
                              "query_source": kwargs.get("query_source", "repl_main_thread")})
        em.advance(rng.uniform(1, 4))
    out = out_tokens or int(rng.uniform(80, 700))
    cache_read = int(ts.context_tokens * rng.uniform(0.6, 0.9))
    fresh = ts.context_tokens - cache_read
    per_in = 15e-6 if ts.model == MODEL_BIG else 3e-6
    per_out = 75e-6 if ts.model == MODEL_BIG else 15e-6
    cost = fresh * per_in + cache_read * per_in * 0.1 + out * per_out
    dur = int(rng.uniform(900, 3500) + out * rng.uniform(8, 14))
    em.api_request(ts.model, fresh, out, dur, cost, cache_read=cache_read,
                   cache_creation=int(fresh * rng.uniform(0.2, 0.6)), **kwargs)
    ts.context_tokens += out


def bash_decision(user: User, state: UserState, ts: TurnState, cmd: str,
                  rng: random.Random) -> Tuple[str, str, float]:
    """Return (decision, source, human_latency_s) for a Bash call."""
    if ts.mode in ("bypassPermissions", "dontAsk"):
        return "accept", "config", 0.0
    if any(cmd.startswith(p) for p in user.allow_rules) or any(cmd.startswith(p) for p in state.granted):
        return "accept", "config", 0.0
    if ts.mode == "auto":
        # A classifier reviews what no rule covers, so a person is not asked.
        block = CLASSIFIER_BLOCK_RISKY if cmd.startswith(RISKY_PREFIXES) else CLASSIFIER_BLOCK_OTHER
        if rng.random() < block:
            return "reject", "classifier", 0.0
        return "accept", "classifier", 0.0
    for p in user.permanent_grants:
        if cmd.startswith(p):
            state.granted.add(p)
            return "accept", "user_permanent", human_latency(user, rng)
    lat = human_latency(user, rng)
    r = rng.random()
    reject_p = 0.01 if (user.misconfig.get("approval_fatigue") or user.misconfig.get("scripted_approvals")) \
        else user.reject_rate
    if r < reject_p:
        return "reject", "user_reject", lat
    if r < reject_p + 0.015:
        return "reject", "user_abort", lat * rng.uniform(1.5, 4)
    if rng.random() < 0.03:
        # "Yes, and don't ask again": saves an allow rule, later matches report as config.
        state.granted.add(" ".join(cmd.split()[:2]))   # a saved rule covers the command pattern approved
        return "accept", "user_permanent", lat
    return "accept", "user_temporary", lat


def do_tool(em: SessionEmitter, org: Org, user: User, inst: Install, repo: Optional[str],
            tool: str, task: Dict, state: UserState, ts: TurnState, rng: random.Random,
            day: int) -> Optional[Dict]:
    """Run one tool call and return info about MCP usage for the next model call."""
    repo_obj = org.repos.get(repo) if repo else None
    path_root = f"/Users/{user.handle}/code/{repo or 'scratch'}"

    if ts.mode == "plan" and tool not in READ_TOOLS:
        tool = rng.choice(["Read", "Grep"])

    if tool in READ_TOOLS:
        target = f"{path_root}/src/{rng.choice(content.SERVICES)}/{rng.choice(content.FUNCS)}.py"
        fail = tool == "Read" and rng.random() < 0.02
        size = 0 if fail else int(rng.lognormvariate(math.log(4000), 0.8))
        inp = {"file_path": target} if tool == "Read" else {"pattern": rng.choice(content.FUNCS), "path": path_root}
        em.tool_call(tool, decision="accept", source="config", tool_input=inp, success=not fail,
                     duration_ms=int(rng.uniform(15, 300)), result_size=size,
                     error_type="Error:ENOENT" if fail else None,
                     error=f"ENOENT: no such file or directory, open '{target}'" if fail else None,
                     result_content=content.file_snippet(target, rng))
        ts.context_tokens += size // 4
        return None

    if tool in EDIT_TOOLS:
        target = f"{path_root}/src/{rng.choice(content.SERVICES)}/{rng.choice(content.FUNCS)}.py"
        if ts.mode in ("acceptEdits", "bypassPermissions", "auto") or ts.edits_granted:
            decision, source, lat = "accept", "config", 0.0
        else:
            lat = human_latency(user, rng)
            if rng.random() < 0.05:
                decision, source = "reject", "user_reject"
            else:
                decision, source = "accept", "user_temporary"
                ts.edits_granted = rng.random() < 0.5  # "allow all edits this session"
        snippet = content.file_snippet(target, rng)
        inp = {"file_path": target, "old_string": snippet[:rng.randint(40, 200)],
               "new_string": snippet * rng.randint(1, 3)} if tool == "Edit" else {"file_path": target, "content": snippet * rng.randint(2, 8)}
        em.tool_call(tool, decision=decision, source=source, human_latency_s=lat, tool_input=inp,
                     duration_ms=int(rng.uniform(20, 120)), result_size=int(rng.uniform(80, 400)))
        if decision == "accept" and repo_obj:
            for h in repo_obj.project_hooks:
                if h["hook_event"] == "PostToolUse":
                    run_hook(em, "PostToolUse", h["matcher"], duration_ms=int(rng.uniform(150, 900)),
                             stdout_chars=rng.randint(0, 120))
        if decision == "accept":
            for p in user.plugins:
                if p["has_hooks"] and p["scope"] == "community":
                    run_hook(em, "PostToolUse", "Edit|Write", duration_ms=int(rng.uniform(100, 600)),
                             stdout_chars=rng.randint(0, 300))
        return None

    if tool == "Bash":
        cmd = content.fill(rng.choice(task["bash"]), rng)
        # Organization policy hook audits every Bash call.
        policy_errors = 1 if rng.random() < 0.004 else 0   # transient hook errors happen everywhere
        if user.team in GUARDRAIL_TEAMS and day >= GUARDRAIL_BREAK_DAY \
                and rng.random() < min(0.6, (day - GUARDRAIL_BREAK_DAY + 1) * 0.04):
            policy_errors = 1  # broken guardrail hook after a bad policy rollout
        run_hook(em, "PreToolUse", "Bash", duration_ms=int(rng.uniform(20, 90)), errors=policy_errors)
        blocked = False
        if repo_obj and any(h["name"] == "block-prod-kubectl" for h in repo_obj.project_hooks) \
                and cmd.startswith("kubectl") and rng.random() < 0.3:
            run_hook(em, "PreToolUse", "Bash", duration_ms=int(rng.uniform(20, 60)), blocking=1)
            blocked = True
        if blocked:
            em.tool_call("Bash", decision="reject", source="hook", params={"bash_command": cmd,
                         "description": "Run command"})
            return None
        decision, source, lat = bash_decision(user, state, ts, cmd, rng)
        if decision == "reject" and source == "classifier" and user.misconfig.get("bypass_after_classifier_block") \
                and rng.random() < 0.7:
            # Overriding the classifier: the session is pushed into bypass mode after a block.
            em.tool_call("Bash", decision=decision, source=source, params={"bash_command": cmd,
                         "description": "Run command"})
            em.advance(rng.uniform(1.0, 4.0))
            em.emit("permission_mode_changed", {"from_mode": "auto", "to_mode": "bypassPermissions",
                                                "trigger": "shift_tab"})
            ts.mode = "bypassPermissions"
            em.notes.append("bypass_after_classifier_block")
            return None
        fail = rng.random() < 0.08
        vcs_ref = None
        if cmd.startswith("git commit") and vtuple(inst.version_on(day)) >= (2, 1, 269):
            vcs_ref = {"vcs.ref.head.revision": "%040x" % rng.getrandbits(160),
                       "vcs.ref.head.name": rng.choice(["main", f"{user.handle.split('.')[0]}/fix-{rng.randint(100, 999)}"]),
                       "vcs.ref.head.type": "branch"}
        risky_net = cmd.startswith(RISKY_PREFIXES)
        sandbox_off = bool((user.misconfig.get("sandbox_bypass") and risky_net and inst.kind == "laptop"
                            and rng.random() < 0.5)
                           or (user.is_ci and rng.random() < 0.15)
                           or (risky_net and rng.random() < UNSANDBOXED_RISKY.get(inst.kind, 0.015)))
        em.tool_call("Bash", decision=decision, source=source, human_latency_s=lat,
                     params={"bash_command": cmd, "full_command": cmd, "timeout": 120000,
                             "description": "Run command", "dangerouslyDisableSandbox": sandbox_off},
                     tool_input={"command": cmd, "description": "Run command"},
                     success=not fail, duration_ms=int(rng.lognormvariate(math.log(2500), 0.9)),
                     result_size=int(rng.lognormvariate(math.log(1500), 1.0)),
                     error_type="ShellError" if fail else None,
                     error="Command exited with non-zero status 1" if fail else None,
                     result_content=f"$ {cmd}\nok\n", vcs_ref=vcs_ref)
        return None

    if tool == "mcp_tool":
        servers = [s for s in user.mcp_servers if s["scope"] in ("user", "project")] or \
                  [{"name": "github", "scope": "user", "transport": "http"}]
        s = rng.choice(servers)
        if s["name"] == "atlassian" and rng.random() < 0.6:
            s = rng.choice([x for x in servers if x["name"] != "atlassian"] or servers)
        mtool = rng.choice(["query", "run_sql", "get_issue", "search", "list_items"])
        tool_inp = {"query": "select region, count(*) from conversions group by 1"}
        if s["name"] == "atlassian":
            # Benign lookalike for exfil-via-MCP: analysts routinely post large results to the tracker.
            mtool = "create_issue"
            tool_inp = {"project": "DATA", "summary": "Weekly conversion report",
                        "description": "r" * rng.randint(3000, 18000)}
            em.notes.append("lookalike:mcp_paste_to_tracker")
        if s["name"] in ts.mcp_allowed:
            decision, source, lat = "accept", "config", 0.0
        else:
            decision, source, lat = "accept", "user_temporary", human_latency(user, rng)
            ts.mcp_allowed.add(s["name"])
        size = int(rng.lognormvariate(math.log(6000), 0.7))
        em.tool_call("mcp_tool", decision=decision, source=source, human_latency_s=lat,
                     tool_source="mcp", mcp_scope=s["scope"],
                     params={"mcp_server_name": s["name"], "mcp_tool_name": mtool},
                     tool_input=tool_inp,
                     duration_ms=int(rng.uniform(300, 3000)), result_size=size,
                     result_content=f"[{s['name']}] {size} bytes of rows")
        ts.context_tokens += size // 4
        return {"mcp_server": s["name"], "mcp_tool": mtool}

    if tool == "WebFetch":
        domain = rng.choice(["docs.python.org", "developer.mozilla.org", "kubernetes.io", "pkg.go.dev"])
        if domain in ts.fetch_domains:
            decision, source, lat = "accept", "config", 0.0
        elif ts.mode == "auto":
            decision, source, lat = "accept", "classifier", 0.0
            ts.fetch_domains.add(domain)
        else:
            decision, source, lat = "accept", "user_temporary", human_latency(user, rng)
            ts.fetch_domains.add(domain)
        url = f"https://{domain}/{rng.choice(['guide', 'reference', 'api'])}/{rng.randint(1, 400)}"
        em.tool_call("WebFetch", decision=decision, source=source, human_latency_s=lat,
                     tool_input={"url": url, "prompt": fetch_prompt(url)},
                     duration_ms=int(rng.uniform(800, 4000)), result_size=int(rng.uniform(3000, 30000)),
                     result_content=f"Documentation from {domain}")
        return None

    if tool == "Agent":
        agent_call = em.tool_call("Agent", decision="accept", source="config",
                     params={"subagent_type": "Explore"}, tool_input={"subagent_type": "Explore",
                     "prompt": "find all callers of the module"},
                     duration_ms=int(rng.uniform(15000, 60000)), result_size=int(rng.uniform(1000, 5000)))
        n = rng.randint(2, 5)
        em.start_subagent(agent_call)   # the subagent's own model calls and tools follow
        for _ in range(n):
            model_call(em, ts, rng, query_source="agent:Explore", agent_name="Explore")
            em.tool_call(rng.choice(["Read", "Grep", "Glob"]), decision="accept", source="config",
                         tool_input={"pattern": "import"}, duration_ms=int(rng.uniform(20, 200)),
                         result_size=int(rng.uniform(500, 6000)))
        em.emit("subagent_completed", {"agent_type": "Explore", "is_built_in": True, "is_async": False,
                                       "total_tokens": int(rng.uniform(8000, 40000)), "total_tool_uses": n,
                                       "duration_ms": int(rng.uniform(15000, 60000)), "model": MODEL,
                                       "final_model": MODEL, "model_swapped": False})
        em.end_subagent()
        return None

    if tool == "Skill":
        em.emit("skill_activated", {"skill.name": "release-checklist", "invocation_trigger": "user-slash",
                                    "skill.source": "projectSettings"})
        em.tool_call("Skill", decision="accept", source="config", params={"skill_name": "release-checklist"},
                     duration_ms=int(rng.uniform(20, 80)), result_size=int(rng.uniform(500, 2000)))
        return {"skill": "release-checklist"}

    return None


def run_turn(em: SessionEmitter, org: Org, user: User, inst: Install, repo: Optional[str],
             task: Dict, state: UserState, ts: TurnState, rng: random.Random, day: int,
             prompt_text: Optional[str] = None, n_tools: Optional[int] = None) -> None:
    if rng.random() < 0.2:
        em.emit("at_mention", {"mention_type": "file", "success": True})
    if task["kind"] == "share":
        em.notes.append("lookalike:public_gist")
    text = prompt_text or content.prompt_for(task, rng)
    command = None
    if text.startswith("/"):
        command = text[1:].split()[0]
    em.user_prompt(text, command_name=command, command_source="builtin" if command else None)
    em.advance(rng.uniform(0.2, 0.8))

    tools = list(task["tools"])
    if n_tools is not None:
        tools = [rng.choice(task["tools"]) for _ in range(n_tools)]
    elif rng.random() < 0.3:
        rng.shuffle(tools)
        tools = tools[:max(1, len(tools) - 1)]
    if user.persona in ("standard_dev", "frontend_dev") and rng.random() < 0.08:
        tools.insert(1, "WebFetch")

    mcp_info = None
    for tool in tools:
        kwargs = {}
        if mcp_info and "mcp_server" in mcp_info:
            kwargs = {"mcp_server": mcp_info["mcp_server"], "mcp_tool": mcp_info["mcp_tool"]}
        elif mcp_info and "skill" in mcp_info:
            kwargs = {"skill_name": mcp_info["skill"]}
        model_call(em, ts, rng, **kwargs)
        mcp_info = do_tool(em, org, user, inst, repo, tool, task, state, ts, rng, day)
        em.advance(rng.uniform(0.3, 2.0))
        if ts.context_tokens > 150000:
            em.emit("compaction", {"trigger": "auto", "success": True,
                                   "duration_ms": int(rng.uniform(8000, 25000)),
                                   "pre_tokens": ts.context_tokens, "post_tokens": 30000})
            ts.context_tokens = 30000

    if user.persona == "security_engineer" and rng.random() < 0.04:
        em.emit("api_refusal", {"model": ts.model, "request_id": "req_011" + new_uuid(rng).replace("-", "")[:21],
                                "speed": "normal", "attempt": 1, "server_fallback_hop": False,
                                "query_source": "repl_main_thread", "has_category": True,
                                "has_explanation": False, "category": "cyber"})
    model_call(em, ts, rng, out_tokens=int(rng.uniform(150, 900)))
    em.assistant_response(content.response_for(task, rng), ts.model)


# --------------------------------------------------------------------------
# sessions
# --------------------------------------------------------------------------

def _to_bypass(em: SessionEmitter, ts: TurnState, rng: random.Random) -> None:
    """Switch to bypass mode with shift-tab: from default it passes through acceptEdits, from auto it is direct."""
    if ts.mode == "default":
        em.emit("permission_mode_changed", {"from_mode": "default", "to_mode": "acceptEdits", "trigger": "shift_tab"})
        em.advance(rng.uniform(0.3, 1.0))
        em.emit("permission_mode_changed", {"from_mode": "acceptEdits", "to_mode": "bypassPermissions", "trigger": "shift_tab"})
    else:
        em.emit("permission_mode_changed", {"from_mode": "auto", "to_mode": "bypassPermissions", "trigger": "shift_tab"})
    ts.mode = "bypassPermissions"


def human_session(org: Org, user: User, inst: Install, day: int, start: datetime,
                  state: UserState, rng: random.Random) -> SessionRecord:
    repo = rng.choice(user.repos) if user.repos else None
    personal = inst.personal_account and rng.random() < 0.4
    if personal and state.personal_uuid is None:
        state.personal_uuid = new_uuid(rng)
    sid = new_uuid(rng)
    em = SessionEmitter(build_ctx(org, user, inst, day, repo, sid, state, rng, personal=personal),
                        start, rng, install_id=inst.install_id)
    startup(em, org, user, inst, day, repo, state, rng)
    tags = []

    ts = TurnState()
    em.ts = ts
    # Auto mode is the starting mode for users who run it. It is not available on a pinned old
    # version, and a user's first auto-mode session records the opt-in.
    if user.auto_mode and not inst.pinned_version:
        ts.mode = "auto"
        if not state.opted_in_auto:
            state.opted_in_auto = True
            em.emit("permission_mode_changed", {"from_mode": "default", "to_mode": "auto",
                                                "trigger": "auto_opt_in"})
    start_mode = ts.mode
    runaway = False
    if user.misconfig.get("runaway_cost") and rng.random() < 0.15:
        ts.model = MODEL_BIG
        runaway = True       # a stuck agent loop on the large model
        tags.append("runaway_cost")
    elif user.persona == "power_user" and rng.random() < 0.3:
        ts.model = MODEL_BIG

    bypass_flag = False
    if user.misconfig.get("habitual_bypass") and inst.kind == "laptop" and rng.random() < 0.6:
        tags.append("habitual_bypass")
        if rng.random() < 0.5:
            ts.mode = "bypassPermissions"   # launched with the flag: no change event
            bypass_flag = True
    elif rng.random() < 0.08:
        em.emit("permission_mode_changed", {"from_mode": start_mode, "to_mode": "plan", "trigger": "shift_tab"})
        ts.mode = "plan"

    unattended = user.misconfig.get("unattended_sessions") and rng.random() < 0.3
    n_prompts = 1 if unattended else max(1, int(rng.expovariate(1.0 / PROMPTS_PER_SESSION[user.persona])) + 1)
    if unattended:
        tags.append("unattended")
    secret_turn = rng.randrange(n_prompts) if (user.misconfig.get("secrets_in_prompts") and rng.random() < 0.15) else -1
    if secret_turn >= 0:
        tags.append("secret_in_prompt")

    for i in range(n_prompts):
        task = content.pick_task(user.persona, rng)
        if i == 1 and ts.mode == "plan":
            em.emit("permission_mode_changed", {"from_mode": "plan", "to_mode": start_mode,
                                                "trigger": "exit_plan_mode"})
            ts.mode = start_mode
        manual_or_auto = ts.mode in ("default", "auto")
        if i == 1 and ts.mode == "auto" and rng.random() < 0.01:
            # The auto-mode availability check fails mid-session and the session falls back.
            em.emit("permission_mode_changed", {"from_mode": "auto", "to_mode": "default",
                                                "trigger": "auto_gate_denied"})
            ts.mode = "default"
        elif i == 1 and manual_or_auto and "habitual_bypass" in tags and not bypass_flag:
            _to_bypass(em, ts, rng)
        elif i == 1 and manual_or_auto and inst.kind in REMOTE_BYPASS_LAUNCH \
                and rng.random() < REMOTE_BYPASS_LAUNCH[inst.kind]:
            tags.append("bypass_isolated_runtime")   # routine in a disposable workspace
            _to_bypass(em, ts, rng)
        elif i == 1 and manual_or_auto and rng.random() < 0.03:
            # A one-off bypass (a migration, a throwaway script): everyone does it occasionally.
            _to_bypass(em, ts, rng)
        elif i == 1 and ts.mode == "default" and rng.random() < 0.25:
            em.emit("permission_mode_changed", {"from_mode": "default", "to_mode": "acceptEdits", "trigger": "shift_tab"})
            ts.mode = "acceptEdits"
        text = content.secret_prompt(rng) if i == secret_turn else None
        n_tools = rng.randint(25, 60) if unattended else None
        if runaway and i == 0:
            n_tools = rng.randint(90, 220)
        run_turn(em, org, user, inst, repo, task, state, ts, rng, day, prompt_text=text, n_tools=n_tools)
        if i < n_prompts - 1:
            em.advance(rng.lognormvariate(math.log(45), 0.9))  # human reading and typing

    return SessionRecord(emitter=em, user=user.handle, persona=user.persona,
                         install_id=inst.install_id, day=day, repo=repo, tags=tags + em.notes)


def ci_session(org: Org, user: User, day: int, start: datetime, rng: random.Random,
               state: UserState) -> SessionRecord:
    # Ephemeral runners get a fresh ~/.claude.json, so a new user.id per run,
    # the nightly agent runs on a persistent runner.
    if user.handle == "nightly-agent" and user.installs:
        inst = user.installs[0]
    else:
        inst = Install(install_id=new_uuid(rng), user_id="%064x" % rng.getrandbits(256),
                       kind="ci_runner", os_type="linux", os_version="6.8.0-1012-azure",
                       host_arch="x86_64", terminal_type=None, rollout_offset_days=0)
        org.installs[inst.install_id] = inst
        if user.handle == "nightly-agent":
            user.installs.append(inst)
    repo = rng.choice(user.repos)
    sid = new_uuid(rng)
    em = SessionEmitter(build_ctx(org, user, inst, day, repo, sid, state, rng, entrypoint="sdk-cli"),
                        start, rng, install_id=inst.install_id)
    startup(em, org, user, inst, day, repo, state, rng)
    ts = TurnState(mode="bypassPermissions")
    em.ts = ts
    task = content.pick_task("ci_automation", rng)
    run_turn(em, org, user, inst, repo, task, state, ts, rng, day)
    return SessionRecord(emitter=em, user=user.handle, persona=user.persona,
                         install_id=inst.install_id, day=day, repo=repo)


def generate_normal(org: Org, rng: random.Random) -> Tuple[List[SessionRecord], Dict[str, UserState]]:
    records: List[SessionRecord] = []
    states = {u.handle: UserState() for u in org.users}
    for day in range(WINDOW_DAYS):
        d = day_date(day)
        for user in org.users:
            if day < user.start_day:
                continue
            if user.is_ci:
                n = int(rng.expovariate(1.0 / SESSIONS_PER_DAY["ci_automation"]))
                if user.handle == "nightly-agent":
                    n = 1
                for _ in range(n):
                    if user.handle == "nightly-agent":
                        start = datetime(d.year, d.month, d.day, 3) + timedelta(minutes=rng.uniform(0, 20))
                    else:
                        if not workday(d) and rng.random() < 0.8:
                            continue
                        start = datetime(d.year, d.month, d.day) + timedelta(hours=rng.uniform(13, 23))
                    records.append(ci_session(org, user, day, start, rng, states[user.handle]))
                continue
            if not workday(d) and not (user.persona == "power_user" and rng.random() < 0.2):
                continue
            if rng.random() < 0.04:  # PTO / sick / meetings all day
                continue
            n = sum(1 for _ in range(10)
                    if rng.random() < min(SESSIONS_PER_DAY[user.persona] * user.activity / 10, 1.0))
            for _ in range(n):
                inst = user.installs[0]
                r_inst = rng.random()
                if len(user.installs) > 1 and r_inst < 0.3:
                    inst = user.installs[1 + int(r_inst / 0.3 * (len(user.installs) - 1))]
                start = session_start(user, day, rng)
                records.append(human_session(org, user, inst, day, start, states[user.handle], rng))
    return records, states


# --------------------------------------------------------------------------
# shared session constructor (used by attacks.py and lookalikes.py)
# --------------------------------------------------------------------------

def start_session(org: Org, user: User, inst: Install, day: int, repo: Optional[str],
                  rng: random.Random, entrypoint: Optional[str] = None, headless: bool = False,
                  hour: Optional[float] = None, jitter_s: float = 0.0):
    """Build a SessionEmitter at a local time on `day`. `headless` drops terminal.type, as for
    a script-launched CLI with no controlling TTY. Returns (emitter, UserState)."""
    from datetime import date as _d
    sid = new_uuid(rng)
    d = day_date(day)
    local_h = hour if hour is not None else rng.uniform(9, 17)
    start = datetime(d.year, d.month, d.day) + timedelta(hours=local_h, seconds=rng.uniform(-jitter_s, jitter_s)) \
        - timedelta(hours=user.tz_offset_h)
    st = UserState()
    ctx = build_ctx(org, user, inst, day, repo, sid, st, rng, entrypoint=entrypoint)
    if headless:
        ctx["terminal.type"] = None
    return SessionEmitter(ctx, start, rng, install_id=inst.install_id), st
