"""Feature views: structure in every case, and approval latency recoverable from default telemetry."""

import json
from pathlib import Path

import duckdb
import pytest

from otelbaseline import views as F

DATA = Path(__file__).resolve().parent.parent / "data"
pytestmark = pytest.mark.skipif(not (DATA / "normalized" / "P0.parquet").exists(), reason="generate the dataset first")


@pytest.fixture(scope="module")
def con():
    c = duckdb.connect()
    for n in ("P0", "P1"):
        c.execute(f"create view {n.lower()} as select * from '{DATA}/normalized/{n}.parquet'")
    F.build_views(c)
    return c


def test_sess_has_one_row_per_session(con):
    n_sess, n_distinct = con.execute("""select count(*), count(distinct sid) from sess""").fetchone()
    assert n_sess == n_distinct == con.execute('select count(distinct "session.id") from p0').fetchone()[0]


def test_session_counts_add_up(con):
    bad = con.execute("""select count(*) from sess where n_prompted + n_perm + n_config > n_results""").fetchone()[0]
    assert bad == 0
    assert con.execute("select min(day), max(day) from sess").fetchone()[0] >= 0


def test_approval_latency_separates_scripted_fatigued_and_ordinary_users(con):
    users = json.loads((DATA / "labels" / "misconfig.json").read_text())["users"]
    med = con.execute("""select username, median(gap_s) m from dgap
                         where source in ('user_temporary', 'user_permanent') and username is not null
                         group by 1""").df().set_index("username").m
    def group(pred):
        return med.reindex([h for h, u in users.items() if not u["is_ci"] and pred(u)]).dropna()
    scripted = group(lambda u: u["misconfig"]["scripted_approvals"])
    fatigue = group(lambda u: u["misconfig"]["approval_fatigue"])
    ordinary = group(lambda u: not u["misconfig"]["scripted_approvals"] and not u["misconfig"]["approval_fatigue"])
    assert scripted.max() < 0.5 < fatigue.median() < ordinary.median()
    assert ordinary.std() > 0.5, "ordinary users should differ from one another"


def test_parsed_tool_fields_match_the_json(con):
    df = con.execute("select tool_input, tool_parameters, file_path, url, bash_command, argv0, sandbox_off, mcp_server "
                     "from e1 where tool_input is not null or tool_parameters is not null").df()
    for r in df.itertuples():
        inp = json.loads(r.tool_input) if isinstance(r.tool_input, str) and r.tool_input.endswith("}") else {}
        par = json.loads(r.tool_parameters) if isinstance(r.tool_parameters, str) else {}
        assert (r.file_path or None) == inp.get("file_path") or not inp
        assert (r.bash_command or None) == (par.get("full_command") or par.get("bash_command"))
        assert (r.mcp_server or None) == par.get("mcp_server_name")
        if r.bash_command:
            assert r.argv0 == r.bash_command.split(" ")[0]


def test_helpers_use_no_regular_expressions():
    from pathlib import Path
    for f in (Path(__file__).resolve().parent.parent / "otelbaseline").glob("*.py"):
        assert "regexp" not in f.read_text(), f.name
