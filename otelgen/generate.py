"""Generate the dataset: raw OTLP per profile, normalized Parquet, and ground truth.

Usage: python3 -m otelgen.generate --out data --seed 42 [--days 60]

Layout:
  data/raw/P0/logs.jsonl.gz      default profile
  data/raw/P1/logs.jsonl.gz      fleet profile, every telemetry setting on
  data/raw/P2/traces.jsonl.gz    spans from the fleet profile (enhanced telemetry beta)
  data/normalized/P{0,1}.parquet
  data/normalized/spans.parquet  one row per span from the P2 traces
  data/endpoint/*.parquet        EDR-style process, file and network events for the same sessions
  data/labels/sessions.json      per-session ground truth
  data/labels/misconfig.json     per-user and per-install misconfiguration ground truth
"""

import argparse
import gzip
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from . import behavior, population
from .noise import apply_noise
from .normalize import normalize, normalize_traces
from .population import build_org, device_misconfig
from .renderer import render_logs, render_traces


def write_lines(path: Path, lines) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt") as f:
        for line in lines:
            f.write(line + "\n")
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--days", type=int, default=population.WINDOW_DAYS)
    args = ap.parse_args(argv)

    population.WINDOW_DAYS = behavior.WINDOW_DAYS = args.days
    out = Path(args.out)
    rng = random.Random(args.seed)

    org = build_org(args.seed)
    records, _ = behavior.generate_normal(org, rng)
    from .attacks import generate_attacks
    from .lookalikes import credential_setup, hook_rollout, scheduled_headless
    lookalikes = hook_rollout(org, random.Random(args.seed + 5)) + \
        scheduled_headless(org, random.Random(args.seed + 6)) + \
        credential_setup(org, random.Random(args.seed + 8))
    records += lookalikes
    attack_records = generate_attacks(org, random.Random(args.seed + 7))
    records += attack_records
    print(f"lookalike sessions: {len(lookalikes)}")
    print(f"attack sessions: {sum(1 for r in attack_records if r.emitter.events)} "
          f"({sum(1 for r in attack_records if not r.emitter.events)} blind stages)")
    apply_noise(records, org.installs, random.Random(args.seed + 1))

    events = [e for r in records for e in r.emitter.events]
    spans = [s for r in records for s in r.emitter.spans]
    skew = {iid: inst.clock_skew_s for iid, inst in org.installs.items()}

    def resource(install_id, t):
        inst = org.installs[install_id]
        if t is None:
            return inst.resource(0)
        day = (t.date() - population.WINDOW_START).days
        return inst.resource(max(day, 0))

    print(f"{len(org.users)} users, {len(records)} sessions, {len(events)} IR events")
    for profile in ("P0", "P1"):
        n = write_lines(out / "raw" / profile / "logs.jsonl.gz",
                        render_logs(events, resource, profile, skew))
        rows = normalize(out / "raw" / profile / "logs.jsonl.gz", _mk(out / "normalized") / f"{profile}.parquet")
        print(f"{profile}: {n} export batches, {rows} log records")
    n = write_lines(out / "raw" / "P2" / "traces.jsonl.gz", render_traces(spans, resource, "P2"))
    rows = normalize_traces(out / "raw" / "P2" / "traces.jsonl.gz", _mk(out / "normalized") / "spans.parquet")
    print(f"P2 traces: {n} export batches, {rows} spans")

    from .endpoint import generate as generate_endpoint
    counts = generate_endpoint(records, org, out / "endpoint")
    print("endpoint: " + ", ".join(f"{v} {k}" for k, v in counts.items()))

    labels = _mk(out / "labels")
    sessions = {
        r.emitter.session_id: {
            "user": r.user, "persona": r.persona, "install_id": r.install_id, "day": r.day,
            "repo": r.repo, "is_attack": r.is_attack, "attack": r.attack, "tags": r.tags,
        } for r in records
    }
    (labels / "sessions.json").write_text(json.dumps(sessions, indent=1))
    misconfig = {
        "users": {u.handle: {"persona": u.persona, "team": u.team, "is_ci": u.is_ci,
                             "account_uuid": u.account_uuid, "auto_mode": u.auto_mode,
                             "misconfig": u.misconfig,
                             "installs": [i.install_id for i in u.installs]} for u in org.users},
        "installs": {iid: {"user_id": inst.user_id, "kind": inst.kind, "runtime": inst.runtime,
                           **device_misconfig(inst)}
                     for iid, inst in org.installs.items() if inst.kind != "ci_runner"},
        "org": {"policy_sha256": org.policy_sha256,
                "repos_with_project_hooks": [n for n, r in org.repos.items() if r.project_hooks],
                "guardrail_hook_failures": {"teams": list(population.GUARDRAIL_TEAMS),
                                            "from_day": population.GUARDRAIL_BREAK_DAY},
                "hook_rollout": population.HOOK_ROLLOUT,
                "test_window_start_day": 30},
    }
    (labels / "misconfig.json").write_text(json.dumps(misconfig, indent=1))


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


if __name__ == "__main__":
    main()
