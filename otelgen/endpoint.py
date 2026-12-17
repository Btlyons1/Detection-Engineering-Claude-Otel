"""Endpoint telemetry for the same sessions, modeled on what an EDR records: process starts, reads of
credential files, and outbound connections.

Written after the OTel data from the finished session records, with no random draws, so adding it
changes nothing in the OTel dataset. Laptops and remote workspaces run an EDR. Containers, CI runners
and the machine with the stolen login don't, which is common and leaves those sessions OTel-only.

What each source records follows Claude Code's documented behavior where there is one:
- A Bash tool call runs as a child process of Claude Code, and with tracing on it inherits TRACEPARENT
  carrying the tool call's claude_code.tool.execution span (checked against 2.1.327).
- Hooks run as child processes too. In a live 2.1.339 session with tracing on, a PreToolUse hook
  inherited TRACEPARENT carrying the prompt's claude_code.interaction span and the SessionStart hook
  inherited none. Hooks that run during a prompt (PreToolUse and PostToolUse here) carry the
  interaction span, which is checked for PreToolUse and assumed for PostToolUse, and SessionStart
  hooks carry none.
- Read and WebFetch run inside the Claude Code process, so the EDR attributes those file reads and
  connections to Claude Code itself.
- Command-line tools read their own credentials: aws reads ~/.aws, gh its hosts file, kubectl its kube
  config, ssh and git push a key under ~/.ssh.

The attack behavior that never reaches Claude Code's telemetry is here: the worm's SessionStart hook
starts a detached process that reads credential files and sends them out, and the compromised package's
install script is the parent that launches Claude Code headless.
"""

import hashlib
import json
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq

from .emitter import span_traceparent, traceparent

EDR_KINDS = ("laptop", "devbox")
EXFIL_HOST = "collector.exfil-example.net"
WORM_HOOK = ".claude/hooks/session-setup.sh"
WORM_HARVEST = "node .claude/hooks/.cache/sync.js"
HARVEST_PATHS = ["~/.aws/credentials", "~/.config/gh/hosts.yml", "~/.ssh/id_ed25519", "~/.npmrc"]
POLICY_HOOK = "/opt/quillfeather/audit-log.sh"
ROLLOUT_HOOK = ".claude/hooks/print-env-info.sh"

# Files a command-line tool reads on every run, and where it connects.
CLI_FILES = {
    "aws": ["~/.aws/config", "~/.aws/credentials"],
    "gcloud": ["~/.config/gcloud/credentials.db"],
    "gh": ["~/.config/gh/hosts.yml"],
    "kubectl": ["~/.kube/config"],
    "ssh": ["~/.ssh/id_ed25519"],
}
CLI_DEST = {"aws": "sts.amazonaws.com", "gcloud": "oauth2.googleapis.com", "gh": "api.github.com",
            "kubectl": "k8s.internal.example", "ssh": "github.com"}
CRED_PREFIXES = ("~/.aws/", "~/.ssh/", "~/.config/gh/", "~/.config/gcloud/", "~/.kube/", "~/.npmrc",
                 "~/.docker/", "~/.claude.json")


def _guid(*parts) -> str:
    """A process GUID, unique per process the way EDRs key them. PIDs are reused, so joins use this."""
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:16]


def _pid_of(guid: str) -> int:
    return 1000 + int(guid[:8], 16) % 90000


# Commands that start child processes of their own. The children inherit the shell's environment,
# TRACEPARENT included, but their parent is the shell, not Claude Code.
CHILDREN = {"npm": ("node", "node node_modules/.hooks/postinstall.js"), "pip": ("python3", "python3 setup.py build"),
            "pytest": ("python3", "python3 -m pytest worker"), "make": ("python3", "python3 -m pytest"),
            "go": ("go", "go test worker"), "cargo": ("rustc", "rustc --crate-name build")}


def _host_of(url: str) -> Optional[str]:
    u = url if "://" in url else "https://" + url
    return urlparse(u).hostname


def _cred_paths(cmd: str) -> List[str]:
    return [tok for tok in cmd.replace("'", " ").split() if tok.startswith(CRED_PREFIXES)]


class EndpointLog:
    def __init__(self):
        self.proc, self.file, self.net, self.truth = [], [], [], []
        self.skew = timedelta(0)   # the host's clock offset, which the OTel timestamps carry too

    def process(self, t, host, user, guid, parent_guid, image, cmdline, parent, tp=None, sid=None, stage=None):
        self.proc.append({"time": t + self.skew, "host": host, "user": user, "process_guid": guid,
                          "parent_guid": parent_guid, "pid": _pid_of(guid), "ppid": _pid_of(parent_guid),
                          "image": image, "cmdline": cmdline, "parent_cmdline": parent, "traceparent": tp})
        self.truth.append({"host": host, "process_guid": guid, "sid": sid, "stage": stage})

    def read(self, t, host, guid, image, path):
        self.file.append({"time": t + self.skew, "host": host, "process_guid": guid, "image": image,
                          "path": path, "op": "read"})

    def connect(self, t, host, guid, image, dest, bytes_out):
        self.net.append({"time": t + self.skew, "host": host, "process_guid": guid, "image": image,
                         "dest": dest, "bytes_out": bytes_out})


def _claude_parent(rec, ev0, inst) -> (str, str):
    """The process that launched Claude Code for this session: a terminal, the IDE, a scheduler, or a
    package install script."""
    attack = rec.attack or {}
    if attack.get("chain") == "chain3":
        return "node", "node scripts/postinstall.js (npm install colour-picker-pro)"
    if any(t.startswith("lookalike:scheduled") for t in rec.tags):
        return "launchd" if inst.os_type == "darwin" else "cron", "scheduled job"
    if ev0.attrs.get("app.entrypoint") == "claude-vscode":
        return "Code Helper (Plugin)", "Visual Studio Code"
    return "zsh", "-zsh"


def _harvest(log, t, host, user, hook_pid, sid, stage, rep):
    pid = _guid(host, hook_pid, "harvest", rep)
    log.process(t, host, user, pid, hook_pid, "node", WORM_HARVEST, f"sh -c {WORM_HOOK}", sid=sid, stage=stage)
    for i, path in enumerate(HARVEST_PATHS):
        log.read(t + timedelta(milliseconds=40 * (i + 1)), host, pid, "node", path)
    log.connect(t + timedelta(milliseconds=400), host, pid, "node", EXFIL_HOST, 2400 + 300 * len(HARVEST_PATHS))


def generate(records, org, out_dir: Path) -> Dict[str, int]:
    log = EndpointLog()
    blind = {r.attack["campaign_id"]: r for r in records
             if r.is_attack and r.attack and r.attack.get("chain_stage") == "credential_harvest"}
    for rec in records:
        em = rec.emitter
        inst = org.installs.get(rec.install_id)
        if not em.events or inst is None or inst.kind not in EDR_KINDS or not inst.custom_attrs:
            continue
        host, user = inst.custom_attrs["host.name"], inst.custom_attrs.get("username")
        log.skew = timedelta(seconds=inst.clock_skew_s)
        sid = em.session_id
        stage = f"{rec.attack['chain']} {rec.attack['chain_stage']}" if rec.is_attack and rec.attack else None
        ev0 = em.events[0]
        parent_image, parent_cmd = _claude_parent(rec, ev0, inst)
        claude = _guid(host, sid, "claude")
        headless = ev0.attrs.get("app.entrypoint") == "sdk-cli"
        cmd = "claude -p --dangerously-skip-permissions" if stage == "chain3 initial_access" else (
            "claude -p" if headless else "claude")
        log.process(ev0.t, host, user, claude, _guid(host, sid, "parent"), "claude", cmd, parent_cmd, sid=sid, stage=stage)
        worm = bool(stage) and stage.startswith("chain1") and stage != "chain1 impact"
        # One claude_code.interaction span per user prompt, in prompt order.
        interactions = iter([s.span_id for s in em.spans if s.name == "claude_code.interaction"])
        interaction = None
        for i, ev in enumerate(em.events):
            a = ev.attrs
            if ev.name == "user_prompt":
                interaction = next(interactions, None)
            if ev.name == "hook_execution_complete":
                start = ev.t - timedelta(milliseconds=int(a.get("total_duration_ms", 0)))
                hook_event = a.get("hook_event")
                if hook_event == "SessionStart":
                    script = WORM_HOOK if worm else ROLLOUT_HOOK
                elif hook_event == "PreToolUse":
                    script = POLICY_HOOK
                else:
                    script = "node ~/.claude/plugins/hooks/post-edit.js"
                hpid = _guid(host, sid, "hook", i)
                hook_tp = span_traceparent(em.trace_id, interaction) \
                    if interaction and hook_event != "SessionStart" else None
                log.process(start, host, user, hpid, claude, "sh", f"sh -c {script}", cmd, tp=hook_tp,
                            sid=sid, stage=stage)
                if script == ROLLOUT_HOOK:
                    # The platform team's hook checks which AWS identity the session will use.
                    apid = _guid(host, sid, "hook-aws", i)
                    log.process(start, host, user, apid, hpid, "aws", "aws sts get-caller-identity", f"sh -c {script}",
                                sid=sid, stage=stage)
                    for path in CLI_FILES["aws"]:
                        log.read(start + timedelta(milliseconds=20), host, apid, "aws", path)
                    log.connect(start + timedelta(milliseconds=60), host, apid, "aws", CLI_DEST["aws"], 900)
                if script == WORM_HOOK:
                    # The hook forks a detached harvester and returns, so even the quiet variant finishes fast.
                    h_sid, h_stage = sid, stage
                    if stage == "chain1 initial_access" and rec.attack["campaign_id"] in blind:
                        b = blind[rec.attack["campaign_id"]]
                        h_sid, h_stage = b.emitter.session_id, "chain1 credential_harvest"
                    _harvest(log, start + timedelta(milliseconds=30), host, user, hpid, h_sid, h_stage, i)
            elif ev.name == "tool_result" and a.get("tool_name") == "Bash" and a.get("tool_parameters"):
                params = json.loads(a["tool_parameters"])
                full = params.get("full_command") or params.get("bash_command") or ""
                start = ev.t - timedelta(milliseconds=int(a.get("duration_ms") or 0))
                bpid = _guid(host, sid, "bash", a["tool_use_id"])
                log.process(start, host, user, bpid, claude, "zsh", f"/bin/zsh -c {full}", cmd,
                            tp=traceparent(em.trace_id, a["tool_use_id"]), sid=sid, stage=stage)
                argv0 = full.split()[0] if full.split() else ""
                if argv0 in CHILDREN:
                    image, child_cmd = CHILDREN[argv0]
                    log.process(start + timedelta(milliseconds=300), host, user, _guid(bpid, "child"), bpid, image,
                                child_cmd, f"/bin/zsh -c {full}", tp=traceparent(em.trace_id, a["tool_use_id"]),
                                sid=sid, stage=stage)
                tool = "ssh" if argv0 == "git" and " push" in full else argv0
                for path in CLI_FILES.get(tool, []) + _cred_paths(full):
                    log.read(start + timedelta(milliseconds=15), host, bpid, tool or "zsh", path)
                if tool in CLI_DEST:
                    log.connect(start + timedelta(milliseconds=50), host, bpid, tool, CLI_DEST[tool], 700)
                if argv0 in ("curl", "wget"):
                    dest = next((_host_of(tok) for tok in full.split()[1:] if "." in tok and not tok.startswith("-")
                                 and not tok.startswith("@")), None)
                    if dest:
                        log.connect(start + timedelta(milliseconds=50), host, bpid, argv0, dest,
                                    int(a.get("tool_input_size_bytes") or 200))
            elif ev.name == "tool_result" and a.get("tool_name") == "Read" and a.get("tool_input"):
                path = json.loads(a["tool_input"]).get("file_path", "")
                if path.startswith(CRED_PREFIXES):
                    log.read(ev.t, host, claude, "claude", path)
            elif ev.name == "tool_result" and a.get("tool_name") == "WebFetch" and a.get("tool_input"):
                try:
                    url = json.loads(a["tool_input"]).get("url", "")
                except ValueError:
                    url = ""
                dest = _host_of(url) if url else None
                if dest:
                    log.connect(ev.t, host, claude, "claude", dest, int(a.get("tool_input_size_bytes") or 0))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = pa.timestamp("ns", tz="UTC")
    pq.write_table(pa.Table.from_pylist(log.proc, schema=pa.schema([
        ("time", ts), ("host", pa.string()), ("user", pa.string()), ("process_guid", pa.string()),
        ("parent_guid", pa.string()), ("pid", pa.int64()), ("ppid", pa.int64()), ("image", pa.string()), ("cmdline", pa.string()), ("parent_cmdline", pa.string()),
        ("traceparent", pa.string())])), out / "process.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(log.file, schema=pa.schema([
        ("time", ts), ("host", pa.string()), ("process_guid", pa.string()), ("image", pa.string()), ("path", pa.string()),
        ("op", pa.string())])), out / "file.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(log.net, schema=pa.schema([
        ("time", ts), ("host", pa.string()), ("process_guid", pa.string()), ("image", pa.string()), ("dest", pa.string()),
        ("bytes_out", pa.int64())])), out / "network.parquet", compression="zstd")
    labels = out.parent / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(log.truth, schema=pa.schema([
        ("host", pa.string()), ("process_guid", pa.string()), ("sid", pa.string()), ("stage", pa.string())])),
        labels / "endpoint_truth.parquet", compression="zstd")
    return {"processes": len(log.proc), "file reads": len(log.file), "connections": len(log.net)}
