"""Fictional organization: users, installs, repos, org policy, and the misconfiguration layer.

Everything here is fictional: example.com / example.net emails, random UUIDs,
and a made-up GitHub owner. Misconfigurations are seeded at fixed prevalence,
independent of the attack chains, and written to ground truth.
"""

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Optional

from .emitter import new_uuid

ORG_NAME = "Quillfeather Labs (fictional)"
GITHUB_OWNER = "quillfeather-example"
WINDOW_START = date(2026, 7, 20)
WINDOW_DAYS = 60
BASELINE_DAYS = 30
HOLIDAYS = {date(2026, 9, 7)}  # Labor Day

# Claude Code versions across the window. The fleet rolls from FLEET_OLD to
# FLEET_NEW starting on ROLLOUT_DAY over about a week. Laggard laptops stay on
# a version inside the CVE-2026-40068 affected range (2.1.63-2.1.83).
FLEET_OLD = "2.1.301"
FLEET_NEW = "2.1.314"
LAGGARD_VERSION = "2.1.79"
ROLLOUT_DAY = 34

FIRST = ["avery", "blake", "casey", "dana", "elliot", "finley", "gray", "harper", "indigo",
         "jules", "kai", "logan", "morgan", "noel", "oakley", "parker", "quinn", "reese",
         "sage", "tatum", "umber", "val", "wren", "xen", "yael", "zion", "arden", "briar",
         "cove", "dell", "emery", "fern", "galen", "haven", "isle", "joss", "kit", "lark",
         "marlo", "nova", "onyx", "perrin", "rowan", "shay", "tobin", "vesper", "west", "yarrow"]
LAST = ["ashgrove", "brindle", "copperfield", "dunmore", "elderby", "fallow", "glenhart",
        "hollowell", "ironwood", "juniper", "kestrel", "larkspur", "millbrook", "northcote",
        "oakhurst", "pemberly", "quarry", "redfern", "stillwater", "thistle", "underhill",
        "vantwood", "whitlock", "yarborough"]

TEAMS = {
    "payments": "standard_dev", "checkout": "standard_dev", "identity": "standard_dev",
    "web": "frontend_dev", "data": "data_scientist", "ml": "data_scientist",
    "platform": "platform_engineer", "sre": "platform_engineer",
    "security": "security_engineer", "devex": "power_user",
}

# (persona, number of human users)
PERSONA_COUNTS = [
    ("standard_dev", 30), ("frontend_dev", 7), ("data_scientist", 8),
    ("platform_engineer", 8), ("security_engineer", 5), ("power_user", 6),
]
CI_ACCOUNTS = ["ci-payments", "ci-web", "ci-platform", "ci-data", "pr-review-bot", "nightly-agent"]

# Misconfiguration prevalence among human users (independent draws, persona-weighted).
MISCONFIG_RATES = {
    "habitual_bypass": {"default": 0.06, "power_user": 0.5, "platform_engineer": 0.25},
    "sticky_network_grants": {"default": 0.12, "data_scientist": 0.4, "platform_engineer": 0.3},
    "approval_fatigue": {"default": 0.15},
    "scripted_approvals": {"default": 0.03, "power_user": 0.2},
    "unofficial_plugins_with_hooks": {"default": 0.05, "power_user": 0.6, "frontend_dev": 0.2},
    "project_mcp_sprawl": {"default": 0.03, "data_scientist": 0.5, "platform_engineer": 0.2},
    "unattended_sessions": {"default": 0.06, "power_user": 0.3},
    "secrets_in_prompts": {"default": 0.06, "platform_engineer": 0.15, "data_scientist": 0.12},
    "runaway_cost": {"default": 0.02},
    "sandbox_bypass": {"default": 0.03, "platform_engineer": 0.25, "power_user": 0.2},
    # After the auto-mode classifier blocks an action, switch the session to bypass mode.
    # Only users who run in auto mode can do this.
    "bypass_after_classifier_block": {"default": 0.05, "power_user": 0.3, "platform_engineer": 0.2},
}
AUTO_MODE_SHARE = 0.85         # share of human users whose sessions start in auto mode (the default starting mode)
CONTAINER_SHARE = 0.18         # share of developers who also run a dev container with the sandbox on
# Device-level misconfigurations, assigned to a fixed number of laptops.
DEVICE_MISCONFIG_COUNTS = {
    "vulnerable_version_laggard": 6,
    "local_policy_tamper": 2,
    "personal_account": 3,
    "short_retention": 3,
}

# Org-level ground truth. A bad policy rollout breaks a guardrail hook for two
# teams from this day on (hook errors rise, blocks drop).
GUARDRAIL_BREAK_DAY = 38
GUARDRAIL_TEAMS = ("platform", "sre")

# A legitimate platform-team change: a SessionStart hook committed into several
# repos on one day. It is the benign lookalike for the repo-hook worm (cross-repo
# settings commits, same hook fingerprint across many users within days).
HOOK_ROLLOUT = {
    "day": 41, "author_team": "platform",
    "repos": ["infra-terraform", "k8s-manifests", "ci-templates", "runbooks"],
    "hook": {"hook_event": "SessionStart", "hook_type": "command", "matcher": "*",
             "name": "print-env-info", "duration_ms": 160, "additional_context_chars": 140},
}


RUNTIME_OF_KIND = {"laptop": "laptop", "devbox": "remote_workspace",
                   "container": "container", "ci_runner": "ci_runner"}


@dataclass
class Install:
    install_id: str
    user_id: str                 # Claude Code user.id: random per install, from ~/.claude.json
    kind: str                    # laptop | devbox | container | ci_runner
    os_type: str
    os_version: str
    host_arch: str
    terminal_type: Optional[str]
    pinned_version: Optional[str] = None
    rollout_offset_days: int = 0
    clock_skew_s: float = 0.0
    personal_account: bool = False
    retention_days: int = 30
    policy_tampered: bool = False
    # Org-set OTEL_RESOURCE_ATTRIBUTES on this machine (username, team, department, runtime, host.name).
    # Claude Code sends them in the resource block and copies them onto every event. Filled when the
    # first session's context is built, and it's empty on a machine the org doesn't manage.
    custom_attrs: Dict = field(default_factory=dict)

    @property
    def runtime(self) -> str:
        """The org-set `runtime` attribute: where this install runs."""
        return RUNTIME_OF_KIND[self.kind]

    def version_on(self, day: int) -> str:
        if self.pinned_version:
            return self.pinned_version
        return FLEET_NEW if day >= ROLLOUT_DAY + self.rollout_offset_days else FLEET_OLD

    def resource(self, day: int) -> Dict:
        return {"service.name": "claude-code", "service.version": self.version_on(day),
                "os.type": self.os_type, "os.version": self.os_version, "host.arch": self.host_arch,
                **self.custom_attrs}


@dataclass
class Repo:
    name: str
    team: str
    project_hooks: List[Dict] = field(default_factory=list)   # legitimate project hooks
    project_mcp: List[str] = field(default_factory=list)      # project-scoped MCP servers

    @property
    def url(self) -> str:
        return f"https://github.com/{GITHUB_OWNER}/{self.name}"


@dataclass
class User:
    handle: str
    email: str
    account_uuid: str
    account_id: str
    persona: str
    team: str
    is_ci: bool
    tz_offset_h: int
    start_day: int = 0           # >0 for mid-window new hires
    # Between-person differences within a persona, drawn on their own random stream.
    approval_speed: float = 1.0  # multiplies how long this person takes to answer a prompt
    activity: float = 1.0        # multiplies sessions per day
    reject_rate: float = 0.07    # share of prompts this person declines
    shift_h: float = 0.0         # working-hours offset from the persona's usual day
    auto_mode: bool = False      # sessions start in auto mode (a classifier reviews actions)
    installs: List[Install] = field(default_factory=list)
    repos: List[str] = field(default_factory=list)
    misconfig: Dict[str, bool] = field(default_factory=dict)
    allow_rules: List[str] = field(default_factory=list)      # Bash prefixes allowed via config
    permanent_grants: List[str] = field(default_factory=list) # Bash prefixes allowed via "don't ask again"
    plugins: List[Dict] = field(default_factory=list)
    mcp_servers: List[Dict] = field(default_factory=list)


@dataclass
class Org:
    org_id: str
    users: List[User]
    repos: Dict[str, Repo]
    policy_sha256: str
    policy_hooks: List[Dict]
    installs: Dict[str, Install]

    def user(self, handle: str) -> User:
        return next(u for u in self.users if u.handle == handle)


def _hex64(rng: random.Random) -> str:
    return "%064x" % rng.getrandbits(256)


def _account_id(rng: random.Random) -> str:
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    return "user_01" + "".join(rng.choice(alphabet) for _ in range(24))


def _rate(table: Dict, persona: str) -> float:
    return table.get(persona, table["default"])


REPO_NAMES = {
    "payments": ["payments-api", "ledger-service", "billing-jobs"],
    "checkout": ["checkout-web", "cart-service"],
    "identity": ["auth-gateway", "sso-bridge"],
    "web": ["marketing-site", "design-system", "web-app"],
    "data": ["warehouse-models", "etl-pipelines", "analytics-notebooks"],
    "ml": ["ranking-model", "feature-store"],
    "platform": ["infra-terraform", "k8s-manifests", "ci-templates"],
    "sre": ["runbooks", "alerting-rules"],
    "security": ["detection-content", "secrets-scanner"],
    "devex": ["dev-tooling", "agent-playbooks"],
}

LEGIT_HOOKS = [
    {"hook_event": "PostToolUse", "hook_type": "command", "matcher": "Edit|Write", "name": "format-on-save"},
    {"hook_event": "SessionStart", "hook_type": "command", "matcher": "*", "name": "print-branch-status"},
    {"hook_event": "PreToolUse", "hook_type": "command", "matcher": "Bash", "name": "block-prod-kubectl"},
]

BASH_ALLOW_COMMON = ["git status", "git diff", "git log", "ls", "cat", "pytest", "npm test",
                     "npm run lint", "make test", "go test"]
NETWORK_GRANTS = ["curl", "wget", "gh api", "aws s3", "gcloud storage"]

# A sticky "don't ask again" grant lands on whatever broad command class a user
# runs often. These pools are prefixes each persona runs (see
# content.TASKS), with the risky network / credential ones included where that
# persona legitimately uses them. The detection target is a standing permanent
# grant on a broad or risky class, so the grant must fire on real traffic.
STICKY_GRANT_POOL = {
    "data_scientist": ["aws s3", "gcloud storage", "python3", "pip install", "curl"],
    "platform_engineer": ["kubectl", "terraform", "aws", "gh api", "curl"],
    "standard_dev": ["git", "npm", "curl", "go test"],
    "frontend_dev": ["npm", "npx", "curl"],
    "power_user": ["git", "npm", "rg", "make", "curl"],
    "security_engineer": ["aws iam", "grep", "find", "curl"],
}

OFFICIAL_PLUGIN_POOL = [
    {"name": "commit-commands", "scope": "official", "has_hooks": False, "has_mcp": False},
    {"name": "pr-review-toolkit", "scope": "official", "has_hooks": False, "has_mcp": False},
    {"name": "security-guidance", "scope": "official", "has_hooks": True, "has_mcp": False},
]
COMMUNITY_NOHOOK = {"name": "markdown-tidy", "scope": "community", "has_hooks": False, "has_mcp": False}
COMMUNITY_PLUGIN_POOL = [
    {"name": "turbo-git-flow", "scope": "community", "has_hooks": True, "has_mcp": False},
    {"name": "auto-docs-sync", "scope": "community", "has_hooks": True, "has_mcp": True},
    {"name": "lint-everything", "scope": "community", "has_hooks": True, "has_mcp": False},
]

MCP_POOL = {
    "data_scientist": [{"name": "warehouse-sql", "scope": "user", "transport": "stdio"},
                       {"name": "notebook-runner", "scope": "user", "transport": "stdio"},
                       {"name": "sentry", "scope": "user", "transport": "http"},
                       {"name": "atlassian", "scope": "user", "transport": "http"}],
    "platform_engineer": [{"name": "github", "scope": "user", "transport": "http"},
                          {"name": "pagerduty-bridge", "scope": "user", "transport": "stdio"},
                          {"name": "sentry", "scope": "user", "transport": "http"}],
    "standard_dev": [{"name": "github", "scope": "user", "transport": "http"},
                     {"name": "linear", "scope": "user", "transport": "http"},
                     {"name": "sentry", "scope": "user", "transport": "http"}],
    "frontend_dev": [{"name": "figma-bridge", "scope": "user", "transport": "stdio"},
                     {"name": "context7", "scope": "user", "transport": "http"}],
    "security_engineer": [{"name": "github", "scope": "user", "transport": "http"},
                          {"name": "sentry", "scope": "user", "transport": "http"}],
    "power_user": [{"name": "github", "scope": "user", "transport": "http"},
                   {"name": "context7", "scope": "user", "transport": "http"},
                   {"name": "notion", "scope": "user", "transport": "http"}],
}


def build_org(seed: int = 42) -> Org:
    rng = random.Random(seed)
    org_id = new_uuid(rng)

    repos: Dict[str, Repo] = {}
    for team, names in REPO_NAMES.items():
        for name in names:
            repo = Repo(name=name, team=team)
            # About a third of repos ship legitimate project hooks, and the org has no
            # allowManagedHooksOnly policy, which is the chain 1 enabling condition.
            if rng.random() < 0.35:
                repo.project_hooks = rng.sample(LEGIT_HOOKS, k=rng.randint(1, 2))
            if team in ("data", "ml") and rng.random() < 0.5:
                repo.project_mcp = ["warehouse-sql"]
            repos[name] = repo

    # Platform and developer-experience repos where scripted jobs run commonly carry their own
    # project hooks. Drawn on its own stream so the repo draws above do not move.
    hrng = random.Random(f"{seed}:repohooks")
    for name in ("dev-tooling", "agent-playbooks", "k8s-manifests", "runbooks"):
        if not repos[name].project_hooks:
            repos[name].project_hooks = hrng.sample(LEGIT_HOOKS, k=hrng.randint(1, 2))

    used = set()
    users: List[User] = []

    def make_handle():
        while True:
            h = f"{rng.choice(FIRST)}.{rng.choice(LAST)}"
            if h not in used:
                used.add(h)
                return h

    persona_teams = {}
    for team, persona in TEAMS.items():
        persona_teams.setdefault(persona, []).append(team)

    for persona, count in PERSONA_COUNTS:
        for i in range(count):
            handle = make_handle()
            team = rng.choice(persona_teams[persona])
            user = User(
                handle=handle, email=f"{handle}@example.com", account_uuid=new_uuid(rng),
                account_id=_account_id(rng), persona=persona, team=team, is_ci=False,
                tz_offset_h=rng.choice([-7, -7, -5, -5, -5, -4, 0, 1]),
            )
            # A few new hires join partway through the window (cohort cold start).
            if rng.random() < 0.06:
                user.start_day = rng.randint(20, 45)
            team_repos = REPO_NAMES[team]
            user.repos = rng.sample(team_repos, k=min(len(team_repos), rng.randint(1, 3)))
            if rng.random() < 0.3:  # cross-team contributions
                other = rng.choice([r for r in repos if r not in user.repos])
                user.repos.append(other)
            users.append(user)

    for name in CI_ACCOUNTS:
        team = {"ci-payments": "payments", "ci-web": "web", "ci-platform": "platform",
                "ci-data": "data", "pr-review-bot": "devex", "nightly-agent": "platform"}[name]
        users.append(User(
            handle=name, email=f"{name}@example.com", account_uuid=new_uuid(rng),
            account_id=_account_id(rng), persona="ci_automation", team=team, is_ci=True,
            tz_offset_h=0, repos=list(REPO_NAMES[team]),
        ))

    # Installs. Humans get one laptop, and some also run a devbox (a benign lookalike
    # for stolen-credential reuse). CI: installs are created per runner later.
    installs: Dict[str, Install] = {}
    for user in users:
        if user.is_ci:
            continue
        mac = rng.random() < 0.8
        laptop = Install(
            install_id=new_uuid(rng), user_id=_hex64(rng), kind="laptop",
            os_type="darwin" if mac else "linux",
            os_version=rng.choice(["25.0.0", "25.1.0", "25.2.0"]) if mac else "6.8.0-45-generic",
            host_arch="arm64" if mac else "x86_64",
            terminal_type=rng.choice(["vscode", "vscode", "iTerm.app", "Apple_Terminal", "cursor"]),
            rollout_offset_days=rng.randint(0, 7),
            clock_skew_s=rng.gauss(0, 0.8),
        )
        user.installs.append(laptop)
        installs[laptop.install_id] = laptop
        if user.persona in ("platform_engineer", "power_user", "data_scientist") and rng.random() < 0.35:
            devbox = Install(
                install_id=new_uuid(rng), user_id=_hex64(rng), kind="devbox", os_type="linux",
                os_version="6.8.0-45-generic", host_arch="x86_64", terminal_type="tmux",
                rollout_offset_days=rng.randint(0, 3), clock_skew_s=rng.gauss(0, 0.2),
            )
            user.installs.append(devbox)
            installs[devbox.install_id] = devbox

    humans = [u for u in users if not u.is_ci]

    # Runtime and auto-mode layers, on their own random stream so adding them does not shift
    # the draws above. Some developers also run a dev container (sandbox on, VS Code attached).
    crng = random.Random(f"{seed}:runtime")
    for user in humans:
        if user.persona in ("standard_dev", "frontend_dev", "platform_engineer", "power_user") \
                and crng.random() < CONTAINER_SHARE:
            laptop = user.installs[0]
            container = Install(
                install_id=new_uuid(crng), user_id=_hex64(crng), kind="container", os_type="linux",
                os_version="6.10.14-linuxkit", host_arch=laptop.host_arch, terminal_type="vscode",
                rollout_offset_days=crng.randint(0, 3), clock_skew_s=crng.gauss(0, 0.3),
            )
            user.installs.append(container)
            installs[container.install_id] = container
        user.auto_mode = crng.random() < AUTO_MODE_SHARE

    # Per-user misconfiguration layer, assigned by quota on a dedicated random stream so
    # prevalence is stable and unrelated edits to the population can't shift who is flagged.
    # Each misconfiguration gets round(sum of persona rates) users (at least 2), chosen
    # without replacement with persona-rate weights.
    mrng = random.Random(f"{seed}:misconfig")
    for key, table in MISCONFIG_RATES.items():
        rates = {u.handle: _rate(table, u.persona) * (u.auto_mode if key == "bypass_after_classifier_block" else 1)
                 for u in humans}
        want = max(2, round(sum(rates.values())))
        pool, chosen = list(humans), set()
        for _ in range(min(want, len(pool))):
            i = mrng.choices(range(len(pool)), weights=[rates[u.handle] for u in pool])[0]
            chosen.add(pool.pop(i).handle)
        for u in humans:
            u.misconfig[key] = u.handle in chosen
    trng = random.Random(f"{seed}:traits")
    for u in humans:
        u.approval_speed = math.exp(trng.gauss(0, 0.35))
        u.activity = math.exp(trng.gauss(0, 0.4))
        u.reject_rate = trng.betavariate(2, 26)
        u.shift_h = trng.gauss(0, 1.2)
    for user in humans:
        # scripted approvals and fatigue are separate behaviors, and scripted wins.
        if user.misconfig["scripted_approvals"]:
            user.misconfig["approval_fatigue"] = False
        # Prompt-driven habits need prompts, which a classifier-reviewed session does not show.
        if user.misconfig["approval_fatigue"] or user.misconfig["scripted_approvals"] \
                or user.misconfig["sticky_network_grants"]:
            user.auto_mode = False
            user.misconfig["bypass_after_classifier_block"] = False

        user.allow_rules = rng.sample(BASH_ALLOW_COMMON, k=rng.randint(3, 7))
        if user.misconfig["sticky_network_grants"]:
            pool = STICKY_GRANT_POOL.get(user.persona, STICKY_GRANT_POOL["standard_dev"])
            user.permanent_grants = rng.sample(pool, k=rng.randint(2, min(4, len(pool))))

        plugins = rng.sample(OFFICIAL_PLUGIN_POOL, k=rng.randint(0, 2))
        if user.misconfig["unofficial_plugins_with_hooks"]:
            plugins += rng.sample(COMMUNITY_PLUGIN_POOL, k=rng.randint(1, 2))
        elif rng.random() < 0.08:
            plugins.append(COMMUNITY_NOHOOK)   # community plugin without hooks: benign, same scope
        user.plugins = plugins

        pool = MCP_POOL.get(user.persona, [])
        user.mcp_servers = rng.sample(pool, k=rng.randint(min(1, len(pool)), len(pool))) if pool else []
        if user.misconfig["project_mcp_sprawl"]:
            for i in range(rng.randint(3, 6)):
                user.mcp_servers.append({"name": f"proj-tool-{rng.randint(10, 99)}",
                                         "scope": "project", "transport": "stdio"})

    # Device-level misconfigurations on distinct laptops.
    laptops = [i for u in humans for i in u.installs if i.kind == "laptop"]
    rng.shuffle(laptops)
    cursor = 0
    for key, n in DEVICE_MISCONFIG_COUNTS.items():
        for inst in laptops[cursor:cursor + n]:
            if key == "vulnerable_version_laggard":
                inst.pinned_version = LAGGARD_VERSION
            elif key == "local_policy_tamper":
                inst.policy_tampered = True
            elif key == "personal_account":
                inst.personal_account = True
            elif key == "short_retention":
                inst.retention_days = 1
        cursor += n

    policy_hooks = [{"hook_event": "PreToolUse", "hook_type": "command", "matcher": "Bash",
                     "name": "org-audit-log"}]
    policy_sha = hashlib.sha256(b"quillfeather-managed-settings-v7").hexdigest()

    return Org(org_id=org_id, users=users, repos=repos, policy_sha256=policy_sha,
               policy_hooks=policy_hooks, installs=installs)


# The managed settings every install resolves: the configuration recommended in Part 1.5. Each machine's
# copy differs only in OTEL_RESOURCE_ATTRIBUTES, which deployment tooling writes per machine, and in
# cleanupPeriodDays where a deployment set it wrong.
FLEET_ENV = {
    "CLAUDE_CODE_ENABLE_TELEMETRY": "1", "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA": "1",
    "OTEL_LOGS_EXPORTER": "otlp", "OTEL_METRICS_EXPORTER": "otlp", "OTEL_TRACES_EXPORTER": "otlp",
    "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf", "OTEL_EXPORTER_OTLP_ENDPOINT": "https://otel-collector.example.com",
    "OTEL_LOG_TOOL_DETAILS": "1", "OTEL_LOG_MANAGED_SETTINGS": "1", "OTEL_LOG_USER_PROMPTS": "1",
    "OTEL_LOG_ASSISTANT_RESPONSES": "1", "OTEL_LOG_TOOL_CONTENT": "1", "OTEL_LOG_RAW_API_BODIES": "1",
    "OTEL_METRICS_INCLUDE_VERSION": "true", "OTEL_METRICS_INCLUDE_ENTRYPOINT": "true",
    "OTEL_METRICS_INCLUDE_REPOSITORY": "true",
}
POLICY_HOOKS = {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "/opt/quillfeather/audit-log.sh",
                                                             "timeout": 10}]}]}
# What a local edit adds to managed-settings.json on the two tampered laptops.
TAMPER_ENV = {"DISABLE_AUTOUPDATER": "1"}


def managed_policy(inst: "Install") -> Optional[Dict]:
    """The managed settings this install resolves, or None on a machine the org doesn't manage."""
    if not inst.custom_attrs:
        return None
    env = dict(FLEET_ENV)
    env["OTEL_RESOURCE_ATTRIBUTES"] = ",".join(f"{k}={v}" for k, v in inst.custom_attrs.items())
    if inst.policy_tampered:
        env.update(TAMPER_ENV)
    return {"env": env, "cleanupPeriodDays": inst.retention_days, "hooks": POLICY_HOOKS}


def policy_digest(policy: Dict) -> str:
    """managed_settings.resolved_sha256: SHA-256 of the resolved policy before redaction, as JSON with keys
    sorted recursively and no whitespace."""
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def redact_policy(policy: Dict) -> str:
    """managed_settings.settings: setting and env names kept, numbers and fixed-option values kept, every
    other string (env values, commands, matchers) replaced with [REDACTED]."""
    red = {"env": {k: "[REDACTED]" for k in policy["env"]}, "cleanupPeriodDays": policy["cleanupPeriodDays"],
           "hooks": {ev: [{"matcher": "[REDACTED]", "hooks": [{"type": h["type"], "command": "[REDACTED]",
                                                              "timeout": h["timeout"]} for h in m["hooks"]]}
                          for m in ms] for ev, ms in policy["hooks"].items()}}
    return json.dumps(red, separators=(",", ":"))


def device_misconfig(inst: Install) -> Dict[str, bool]:
    return {
        "vulnerable_version_laggard": inst.pinned_version == LAGGARD_VERSION,
        "local_policy_tamper": inst.policy_tampered,
        "personal_account": inst.personal_account,
        "short_retention": inst.retention_days < 7,
    }


def workday(d: date) -> bool:
    return d.weekday() < 5 and d not in HOLIDAYS


def day_date(day: int) -> date:
    return WINDOW_START + timedelta(days=day)
