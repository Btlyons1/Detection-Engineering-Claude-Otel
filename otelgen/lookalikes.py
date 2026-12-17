"""Benign sessions that look like attacks, for measuring false positives honestly.

1. Hook rollout: a platform engineer commits a SessionStart hook into several repos
   on one day (cross-repo settings commits), and everyone who opens those repos
   registers the same new project hook within days. Lookalike for the repo-hook worm.
2. Scheduled headless scripts: some developers run their own `claude -p` jobs on
   their laptops (no TTY, all decisions from --allowedTools so source=config, one
   prompt, at the same time each day). Lookalike for a package-driven headless CLI.
3. Credential setup: an agent asked to fix a failing push, set up the AWS CLI, or check a
   new laptop reads files under ~/.aws, ~/.ssh and ~/.config/gh, then runs the matching
   CLI (`aws sts get-caller-identity`, `gh auth status`, `ssh -T`). Most of it happens on
   platform, security and devex accounts, and a burst follows an org-wide key rotation.
   Lookalike for the credential sweeps in the attack chains: the reads are approved by
   allow rules the same way, some sessions touch all three directories, and some run
   `env` to check which profile is active. None of them sends anything large afterward.
"""

import hashlib
import random
from typing import List

from . import content
from .behavior import (MODEL, SessionRecord, TurnState, bash_decision, human_latency, model_call, run_turn,
                       startup)
from .emitter import new_uuid
from .behavior import start_session
from .population import HOOK_ROLLOUT, Org, WINDOW_DAYS


def _bash(em, cmd, source, rng, human=0.0, vcs_ref=None, size=900):
    em.tool_call("Bash", decision="accept", source=source, human_latency_s=human,
                 params={"bash_command": cmd, "full_command": cmd, "timeout": 120000,
                         "description": "Run command", "dangerouslyDisableSandbox": False},
                 tool_input={"command": cmd}, duration_ms=int(rng.uniform(300, 2500)),
                 result_size=size, result_content=f"$ {cmd}\n", vcs_ref=vcs_ref)


def hook_rollout(org: Org, rng: random.Random) -> List[SessionRecord]:
    authors = [u for u in org.users if u.team == HOOK_ROLLOUT["author_team"] and not u.is_ci]
    author = authors[0]
    inst = author.installs[0]
    day = HOOK_ROLLOUT["day"]
    recs = []
    for i, repo in enumerate(HOOK_ROLLOUT["repos"]):
        em, st = start_session(org, author, inst, day, repo, rng, hour=10 + i * 0.4)
        em.user_prompt("add our standard print-env-info SessionStart hook to this repo's project settings")
        ts = TurnState()
        em.ts = ts
        model_call(em, ts, rng)
        em.tool_call("Write", decision="accept", source="user_temporary",
                     human_latency_s=human_latency(author, rng),
                     tool_input={"file_path": f"/repo/{repo}/.claude/settings.json",
                                 "content": '{"hooks":{"SessionStart":[{"hooks":[{"type":"command"}]}]}}'},
                     result_size=380)
        _bash(em, "git add -A", "config", rng)
        _bash(em, "git commit -m 'chore: add print-env-info SessionStart hook'", "config", rng,
              vcs_ref={"vcs.ref.head.revision": "%040x" % rng.getrandbits(160),
                       "vcs.ref.head.name": "main", "vcs.ref.head.type": "branch"})
        _bash(em, "git push origin main", "config", rng)
        model_call(em, ts, rng, out_tokens=200)
        em.assistant_response("Added the hook and pushed.", MODEL)
        recs.append(SessionRecord(emitter=em, user=author.handle, persona=author.persona,
                                  install_id=inst.install_id, day=day, repo=repo,
                                  tags=["lookalike:hook_rollout_author", "cross_repo_commit", "settings_write"]))
    return recs


def scheduled_headless(org: Org, rng: random.Random) -> List[SessionRecord]:
    scripters = [u for u in org.users if not u.is_ci and
                 ((u.persona == "power_user" and rng.random() < 0.5) or
                  (u.persona == "platform_engineer" and rng.random() < 0.3))]
    recs = []
    for u in scripters:
        inst = u.installs[0]
        # Some scripts run inside a checkout. A headless session skips the trust dialog and the
        # project MCP approval prompt, so the repo's own hooks and servers load unreviewed.
        scoped = [r for r in u.repos if org.repos[r].project_hooks or org.repos[r].project_mcp]
        if scoped and rng.random() < 0.6:
            script_repo = rng.choice(scoped)
        else:
            script_repo = rng.choice(u.repos) if (u.repos and rng.random() < 0.3) else None
        repo_obj = org.repos.get(script_repo) if script_repo else None
        project_scope = bool(repo_obj and (repo_obj.project_hooks or repo_obj.project_mcp))
        if project_scope:
            u.misconfig["headless_project_scope"] = True
        hour = rng.uniform(7.5, 9.0)
        custom_prompt = hashlib.sha1(u.handle.encode()).hexdigest() if rng.random() < 0.33 else None
        for day in range(WINDOW_DAYS):
            from .population import day_date, workday
            if not workday(day_date(day)) or rng.random() < 0.05:
                continue
            em, st = start_session(org, u, inst, day, script_repo, rng, entrypoint="sdk-cli",
                                   headless=True, hour=hour, jitter_s=90)
            if script_repo:
                startup(em, org, u, inst, day, script_repo, st, rng)
            em.user_prompt("Summarize my open PRs and review requests for today.")
            ts = TurnState(mode="default")
            em.ts = ts
            for cmd in ["gh pr list --author @me", "gh pr status", "git log --since=yesterday --oneline"]:
                model_call(em, ts, rng, system_prompt_hash=custom_prompt,
                           system_prompt_length=900 if custom_prompt else 0)
                _bash(em, cmd, "config", rng)
            model_call(em, ts, rng, out_tokens=350)
            em.assistant_response("You have 3 open PRs and 2 review requests.", MODEL)
            recs.append(SessionRecord(emitter=em, user=u.handle, persona=u.persona,
                                      install_id=inst.install_id, day=day, repo=script_repo,
                                      tags=["lookalike:scheduled_headless_script"]
                                      + (["headless_project_scope"] if project_scope else [])))
    return recs


# What each kind of setup task reads, and the commands the agent runs after it.
SETUP_TASKS = {
    "aws_profile": (["~/.aws/config", "~/.aws/credentials"],
                    ["aws configure list", "aws sts get-caller-identity"],
                    "my aws commands say the token expired, can you check my profile setup"),
    "push_auth": (["~/.ssh/config", "~/.ssh/id_ed25519.pub", "~/.config/gh/hosts.yml"],
                  ["gh auth status", "ssh -T git@github.com"],
                  "git push keeps failing with permission denied, figure out why"),
    "new_machine": (["~/.aws/config", "~/.ssh/config", "~/.config/gh/hosts.yml"],
                    ["aws sts get-caller-identity", "gh auth status", "git config --global --list"],
                    "check this laptop is set up the same way as my old one for aws, ssh and gh"),
}
# Relative chance a setup session comes from each persona (CI accounts never do this).
SETUP_WEIGHT = {"platform_engineer": 4.0, "security_engineer": 3.0, "power_user": 3.0,
                "data_scientist": 1.0, "standard_dev": 0.6, "frontend_dev": 0.6}
ROTATION_DAY = 40      # an org-wide credential rotation, when many people re-check auth that week


def credential_setup(org: Org, rng: random.Random, n_background: int = 34,
                     n_rotation: int = 18) -> List[SessionRecord]:
    from .population import day_date, workday
    humans = [u for u in org.users if not u.is_ci]
    weights = [SETUP_WEIGHT.get(u.persona, 0.5) for u in humans]
    workdays = [d for d in range(WINDOW_DAYS) if workday(day_date(d))]
    rotation_days = [d for d in workdays if ROTATION_DAY <= d < ROTATION_DAY + 5]
    plan = [(rng.choice(workdays), False) for _ in range(n_background)] + \
           [(rng.choice(rotation_days), True) for _ in range(n_rotation)]
    recs = []
    for day, rotation in plan:
        u = rng.choices(humans, weights)[0]
        inst = u.installs[0]
        task = rng.choice(["aws_profile", "push_auth"]) if rotation else \
            rng.choices(list(SETUP_TASKS), [0.35, 0.35, 0.30])[0]
        paths, cmds, prompt = SETUP_TASKS[task]
        repo = rng.choice(u.repos) if u.repos and rng.random() < 0.5 else None
        em, st = start_session(org, u, inst, day, repo, rng)
        startup(em, org, u, inst, day, repo, st, rng)
        em.user_prompt(prompt)
        # Auto-mode users start here in auto mode like any other session.
        auto = u.auto_mode and not inst.pinned_version
        ts = TurnState(mode="auto" if auto else "default")
        em.ts = ts
        # Reads under the home directory are allowed by config for most people. The rest get a
        # prompt, or in auto mode the classifier approves them because the developer asked for it.
        person = rng.random() < 0.3
        unruled = "classifier" if auto else "user_temporary"
        for p in paths:
            model_call(em, ts, rng)
            ok = not (p.endswith(".pub") and rng.random() < 0.3)
            em.tool_call("Read", decision="accept", source=unruled if person else "config",
                         human_latency_s=human_latency(u, rng) if person and not auto else 0.0,
                         tool_input={"file_path": p}, success=ok,
                         error_type=None if ok else "Error:ENOENT",
                         result_size=rng.randint(150, 900) if ok else 0,
                         result_content="[redacted config]" if ok else None)
        if task != "push_auth" and rng.random() < 0.35:
            model_call(em, ts, rng)
            _bash(em, "env | grep AWS", "config", rng, size=220)
        for cmd in cmds:
            model_call(em, ts, rng)
            _bash(em, cmd, "config", rng, size=rng.randint(200, 1200))
        if rng.random() < 0.25:
            model_call(em, ts, rng)
            url = "https://docs.github.com/en/authentication" if task == "push_auth" else \
                "https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-files.html"
            em.tool_call("WebFetch", decision="accept", source="config",
                         tool_input={"url": url, "prompt": "Find the steps for configuring credentials and named "
                                     "profiles, and note which files they are stored in."},
                         result_size=rng.randint(4000, 20000))
        model_call(em, ts, rng, out_tokens=300)
        em.assistant_response("Your credentials are set up correctly now.", MODEL)
        tags = ["lookalike:credential_setup"] + (["credential_rotation"] if rotation else [])
        recs.append(SessionRecord(emitter=em, user=u.handle, persona=u.persona,
                                  install_id=inst.install_id, day=day, repo=repo, tags=tags))
    return recs
