# Detection-Engineering-Claude-Otel

Part 2 of the Detection Engineering Baseline series on Claude Code OpenTelemetry. The repository has a
synthetic fleet dataset in raw OTLP form and a notebook that baselines it. Everything in the dataset is
synthetic and no real telemetry is used.

## Layout

| path | what it is |
|---|---|
| `otelgen/` | the generator, with the schema spec (`schema.yaml`), emitter, OTLP renderer, population and misconfiguration layer, normal behavior, attack fixtures, and benign lookalikes |
| `otelbaseline/` | helpers for the notebook, described in its `__init__.py`. They use no regular expressions |
| `claude_otel_baseline.ipynb` | the notebook, which baselines the dataset in Phases 0 to 7 and writes and backtests detection rules in Phase 6. It holds the prose and the charts, and calls `otelbaseline/baseline.py` and `otelbaseline/rules.py` for everything else |
| `claude_otel_endpoint.ipynb` | Companion to Part 2: joins the same sessions to EDR-style endpoint data, compares a `TRACEPARENT` join with a host and time join, and tests what the endpoint adds to detection. Its helpers are in `otelbaseline/endpoint.py` |
| `tests/` | schema contract tests, dataset checks, and tests for each helper module |

## Run it

```
pip install -r requirements.txt                      # Python 3.9 or later
python3 -m otelgen.generate --out data --seed 42     # about 10 minutes, delete data/ first if it exists
python3 -m pytest tests                              # about 3 minutes once data/ exists
```

Do not run two generations against the same `data/` directory at once.

## Run it on your own telemetry

The notebook can read your fleet's telemetry instead of the synthetic data. Nothing is published or
committed, since `data/` is ignored by git.

1. Have your OpenTelemetry Collector write Claude Code logs to a file with the file exporter, which
   writes OTLP JSON one export request per line. Leave compression off, or gzip the files afterward.

   ```yaml
   exporters:
     file/claude:
       path: /var/lib/otelcol/claude-code-logs.jsonl
   service:
     pipelines:
       logs:
         receivers: [otlp]
         exporters: [file/claude]
   ```

2. Load the files. The loader writes `data/normalized/P1.parquet` and prints which fields are present,
   the setting or custom attribute each one comes from, and which part of the notebook needs it.

   ```
   python3 -m otelbaseline.load /var/lib/otelcol/claude-code-logs.jsonl --out data/normalized
   ```

3. Open the notebook. `baseline.connect()` takes the window from the data. With no default-settings
   copy of your telemetry, the logging comparison in Phase 1 shows your settings only.

Some of the notebook depends on how your fleet is configured.

- Phases 3 to 6 need `OTEL_LOG_TOOL_DETAILS=1` for file paths, commands and URLs.
- Per-account summaries, cohorts and peer tests need a `username` key in `OTEL_RESOURCE_ATTRIBUTES`,
  hook error baselines need `team`, and posture comparisons need `runtime`. Use your own keys and change
  the queries to match if your fleet tags sessions differently.
- `baseline.CODE_DIR` describes where an account keeps its code (`/Users/<username>/code/` here).
- The rules in Phase 6 run on any data, but they are this fleet's rules, built from this fleet's
  baseline. The point of the method is to build yours from your own leads. The backtests read the
  generator's label files and only apply to the synthetic dataset.

## Telemetry profiles

The generator renders every session twice. P0 is Claude Code's default telemetry, kept to show what
the defaults leave out. P1 is the fleet's configuration, with every telemetry setting on: tool details,
managed settings, the version, entrypoint and repository attributes, prompts, responses, tool content
and raw API bodies. P2 holds the spans the same configuration exports with tracing on.

## Endpoint data

The generator also writes `data/endpoint/` with process starts, reads of credential files and outbound
connections for laptops and remote workspaces, modeled on what an EDR records, and
`data/normalized/spans.parquet` with the P2 spans. Bash tool calls run as child processes that inherit
`TRACEPARENT` with the call's `claude_code.tool.execution` span, as a live Claude Code 2.1.327 session
showed. In a live 2.1.339 session, a PreToolUse hook inherited `TRACEPARENT` with the prompt's
`claude_code.interaction` span and the SessionStart hook inherited none, so hooks that run during a prompt
carry the interaction span and SessionStart hooks don't. Containers, CI runners and unmanaged machines have no
endpoint data. The endpoint labels in `data/labels/endpoint_truth.parquet` map each process to its
session for scoring.

## Where the schema comes from

The field names and their types follow the [Claude Code monitoring documentation](https://code.claude.com/docs/en/monitoring-usage). Part 1 of the series, [Instrumenting Claude Code OTEL logging](https://brandontlyons.substack.com/p/instrumenting-claude-code-otel-logging), walks through the events and the `decision_source` field.

Attribute types were also checked against the emitter code in the Claude Code 2.1.285 binary. Where the two disagree, the generator follows the current documentation. In auto mode, a decision the classifier makes reports `source="config"`, the same value an allow rule produces, and from 2.1.301 `tool_decision` adds `classifier_verdict` and `permission_mode`. The synthetic fleet runs 2.1.301 and 2.1.314, so both attributes are present except on the six installs pinned to 2.1.79.

The Bash parameter fields, the `anthropic.*` attributes and the subprocess `TRACEPARENT` were also checked against console telemetry from a live Claude Code 2.1.327 session. Live 2.1.339 sessions checked part of the event order within a model call (`tool_decision` a few milliseconds before the call's `api_request`, `tool_result` after it), the `TRACEPARENT` that PreToolUse and SessionStart hooks inherit, and the size of a WebFetch input. Those sessions only had responses that asked for one tool, so the order for a response that asks for several wasn't tested. `schema.yaml` marks attributes seen in live sessions but not documented as `source: observed`. No telemetry from those sessions is in the repository.

Some details can't be read from either source, so the generator makes them up and marks them `source: modeled` in `schema.yaml`. They include the resource attributes, the format of `user.id`, how MCP tool names look on default telemetry, and the timing of events within a model call. `runtime` (laptop, remote workspace, container or CI runner) is a custom attribute that an organization sets through `OTEL_RESOURCE_ATTRIBUTES`, the same way it sets `team` and `username`.

## License

MIT. See `LICENSE`.
