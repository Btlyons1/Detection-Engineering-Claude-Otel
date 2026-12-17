"""Flatten OTLP JSON logs into one row per log record, keyed by the raw attribute names.

Attribute values are stored as strings (booleans as "true"/"false"), the way
most SIEMs index dynamic fields, so the same column can hold the string
`duration_ms` from tool_result and the integer one from api_request. Queries
cast where they need numbers. Output is Parquet, readable from DuckDB.
"""

import gzip
import json
from pathlib import Path
from typing import Iterable, List

import pyarrow as pa
import pyarrow.parquet as pq

from .schema import load_schema

RESOURCE_PREFIX = "resource."
# Log-record fields that become columns of their own. An event attribute with the same
# name (api_request_body has a `body` attribute) is stored under the "attr." prefix.
RESERVED = {"time", "observed_time", "body"}


def _attr_col(key: str) -> str:
    return "attr." + key if key in RESERVED else key


def columns() -> List[str]:
    schema = load_schema()
    cols = set(schema["standard"]) | set(schema["event_common"])
    for attrs in schema["events"].values():
        cols |= set(attrs)
    cols = {_attr_col(c) for c in cols}
    cols |= {RESOURCE_PREFIX + k for k in schema["resource"]}
    return ["time", "observed_time", "body"] + sorted(cols)


def _value(v: dict):
    (kind, val), = v.items()
    if kind == "boolValue":
        return "true" if val else "false"
    if kind == "arrayValue":
        return json.dumps([_value(x) for x in val.get("values", [])])
    return str(val)


def iter_rows(lines: Iterable[str]):
    for line in lines:
        req = json.loads(line)
        for rl in req["resourceLogs"]:
            res = {RESOURCE_PREFIX + a["key"]: _value(a["value"]) for a in rl["resource"]["attributes"]}
            for sl in rl["scopeLogs"]:
                for rec in sl["logRecords"]:
                    row = {"time": int(rec["timeUnixNano"]), "observed_time": int(rec["observedTimeUnixNano"]),
                           "body": rec["body"]["stringValue"]}
                    row.update(res)
                    for a in rec["attributes"]:
                        row[_attr_col(a["key"])] = _value(a["value"])
                    yield row


def normalize(logs_path: Path, out_path: Path, chunk: int = 100_000) -> int:
    cols = columns()
    fields = [pa.field("time", pa.timestamp("ns", tz="UTC")),
              pa.field("observed_time", pa.timestamp("ns", tz="UTC"))]
    fields += [pa.field(c, pa.string()) for c in cols[2:]]
    schema = pa.schema(fields)
    opener = gzip.open if str(logs_path).endswith(".gz") else open
    n = 0
    with opener(logs_path, "rt") as f, pq.ParquetWriter(out_path, schema, compression="zstd") as writer:
        buf = []
        for row in iter_rows(f):
            buf.append(row)
            if len(buf) >= chunk:
                writer.write_table(pa.Table.from_pylist(buf, schema=schema))
                n += len(buf)
                buf = []
        if buf:
            writer.write_table(pa.Table.from_pylist(buf, schema=schema))
            n += len(buf)
    return n


def normalize_traces(traces_path: Path, out_path: Path) -> int:
    """Flatten OTLP JSON traces into one row per span, with the resource's host.name and user attributes."""
    keep = ("tool_use_id", "tool_name", "agent_id", "request_id", "model")
    fields = [pa.field("trace_id", pa.string()), pa.field("span_id", pa.string()),
              pa.field("parent_span_id", pa.string()), pa.field("name", pa.string()),
              pa.field("start", pa.timestamp("ns", tz="UTC")), pa.field("end", pa.timestamp("ns", tz="UTC")),
              pa.field("host.name", pa.string()), pa.field("username", pa.string())]
    fields += [pa.field(k, pa.string()) for k in keep]
    rows = []
    opener = gzip.open if str(traces_path).endswith(".gz") else open
    with opener(traces_path, "rt") as f:
        for line in f:
            req = json.loads(line)
            for rs in req["resourceSpans"]:
                res = {a["key"]: _value(a["value"]) for a in rs["resource"]["attributes"]}
                for ss in rs["scopeSpans"]:
                    for sp in ss["spans"]:
                        attrs = {a["key"]: _value(a["value"]) for a in sp.get("attributes", [])}
                        rows.append({"trace_id": sp["traceId"], "span_id": sp["spanId"],
                                     "parent_span_id": sp.get("parentSpanId"), "name": sp["name"],
                                     "start": int(sp["startTimeUnixNano"]), "end": int(sp["endTimeUnixNano"]),
                                     "host.name": res.get("host.name"), "username": res.get("username"),
                                     **{k: attrs.get(k) for k in keep}})
    pq.write_table(pa.Table.from_pylist(rows, schema=pa.schema(fields)), out_path, compression="zstd")
    return len(rows)
