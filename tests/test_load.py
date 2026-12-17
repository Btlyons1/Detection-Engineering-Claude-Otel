"""The loader turns Collector file-exporter output into the table the notebook reads."""

import json

from otelbaseline import baseline
from otelbaseline.load import load, readiness
from otelgen.renderer import render_logs
from tests.test_contract import smoke_session


def test_load_and_connect_without_labels(tmp_path):
    em, installs = smoke_session()
    export = tmp_path / "export"
    export.mkdir()
    lines = list(render_logs(em.events, installs, "P1", skew={}))
    (export / "claude.jsonl").write_text("\n".join(lines) + "\n")
    parquet = load([export], str(tmp_path / "normalized"))
    ready = readiness(parquet)
    assert ready.loc["tool_input", "share"] > 0 and ready.loc["username", "share"] == 0   # smoke session sets no custom keys
    con = baseline.connect(data_dir=str(tmp_path / "normalized"))
    overview = baseline.profile_overview(con)
    assert int(overview.sessions[0]) == 1
    assert con.execute("select min(day) from e1").fetchone()[0] == 0
