"""Load your own Claude Code telemetry for the notebook.

Point it at the OpenTelemetry Collector's file exporter output (OTLP JSON, one export request per
line, optionally gzipped) and it writes data/normalized/P1.parquet in the layout the notebook reads.
Nothing leaves the machine, and data/ is ignored by git.

    python3 -m otelbaseline.load /var/lib/otelcol/claude-code-logs.jsonl --out data/normalized

It then prints which notebook phases the telemetry can support, based on which settings and custom
attributes are present. Phases 1 to 5 need no labels. Phase 6 defines rules that run on any data, but
its backtests read the generator's label files and only apply to the synthetic dataset.
"""

import argparse
import gzip
import tempfile
from pathlib import Path

import duckdb
import pandas as pd

from otelgen.normalize import normalize

# (field, event that carries it, where it comes from, what needs it). event None means every event.
READINESS = [
    ("tool_input", "tool_result", "OTEL_LOG_TOOL_DETAILS=1", "file, URL and credential tables (Phase 3) and most rules"),
    ("tool_parameters", "tool_decision", "OTEL_LOG_TOOL_DETAILS=1", "Bash commands, sandbox flag and MCP server names"),
    ("app.version", None, "OTEL_METRICS_INCLUDE_VERSION=true", "version checks in Phase 3"),
    ("prompt", "user_prompt", "OTEL_LOG_USER_PROMPTS=1", "prompt context and secrets in prompts"),
    ("attr.body", "api_response_body", "OTEL_LOG_RAW_API_BODIES=1", "request and response pairing"),
    ("managed_settings.settings", "managed_settings_resolved", "OTEL_LOG_MANAGED_SETTINGS=1", "managed settings drift"),
    ("username", None, "OTEL_RESOURCE_ATTRIBUTES username=", "per-account summaries, cohorts and peer tests (Phases 2 and 5)"),
    ("team", None, "OTEL_RESOURCE_ATTRIBUTES team=", "per-team hook error baselines"),
    ("runtime", None, "OTEL_RESOURCE_ATTRIBUTES runtime=", "laptop versus container posture comparisons"),
    ("host.name", None, "OTEL_RESOURCE_ATTRIBUTES host.name=", "joining sessions to endpoint logs"),
]


def _inputs(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.suffix in (".json", ".jsonl", ".gz") and f.is_file())
        else:
            yield p


def load(paths, out_dir: str = "data/normalized") -> Path:
    """Concatenate the exporter files and normalize them into P1.parquet."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tmp:
        for f in _inputs(paths):
            opener = gzip.open if f.suffix == ".gz" else open
            with opener(f, "rt") as src:
                for line in src:
                    if line.strip():
                        tmp.write(line if line.endswith("\n") else line + "\n")
    rows = normalize(Path(tmp.name), out / "P1.parquet")
    Path(tmp.name).unlink()
    print(f"{rows} log records written to {out / 'P1.parquet'}")
    return out / "P1.parquet"


def readiness(parquet: Path) -> pd.DataFrame:
    """Share of events carrying each field the notebook relies on."""
    con = duckdb.connect()
    con.execute(f"create view p1 as select * from '{parquet}'")
    rows = []
    for field, event, setting, need in READINESS:
        where = f"where body = 'claude_code.{event}'" if event else ""
        share = con.execute(f'''select avg(case when "{field}" is not null and "{field}" <> '<REDACTED>' then 1.0 else 0 end)
                                from p1 {where}''').fetchone()[0]
        rows.append({"field": field, "on": event or "every event", "share": round(share or 0.0, 3),
                     "set by": setting, "needed for": need})
    span = con.execute("select min(time)::date, max(time)::date, count(distinct \"session.id\") from p1").fetchone()
    print(f"window {span[0]} to {span[1]}, {span[2]} sessions")
    return pd.DataFrame(rows).set_index("field")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", help="file exporter output files or directories")
    ap.add_argument("--out", default="data/normalized")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    print(readiness(load(args.paths, args.out)).to_string())


if __name__ == "__main__":
    main()
