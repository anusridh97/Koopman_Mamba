"""Small Nsight SQLite fixtures in nanoseconds."""
import sqlite3

import pytest

from scripts.analyze_h200_launches import analyze, main


@pytest.fixture
def db(tmp_path):
    with sqlite3.connect(tmp_path / "probe.sqlite") as conn:
        conn.executescript("""
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            INSERT INTO StringIds VALUES (1,'cudaLaunchKernel_v7000'),(2,'update_2'),(3,'cudaLaunchHostFunc');
            CREATE TABLE NVTX_EVENTS(start, end, text, textId);
            INSERT INTO NVTX_EVENTS VALUES (0,40,'update_1',NULL),(40,80,NULL,2);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, deviceId, correlationId);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (10,20,0,11),(12,17,0,12),(40,45,0,13),(50,60,0,14);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, correlationId, nameId);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1,2,11,1),(2,4,12,1),(36,42,13,1),(42,43,14,1),(20,41,15,3);
        """)
        yield conn
    conn.close()


def test_union_excludes_overlaps_and_counts_only_gap_before_api(db):
    db.executescript("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, deviceId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start, end, deviceId);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (17,29,0);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (29,34,0);
    """)
    m = analyze(db)
    assert (m["kernels"], m["median_ns"], m["p95_ns"]) == (4, 7.5, 10)
    assert (m["busy_ns"], m["gap_ns"], m["gaps"]) == (39, 11, 2)
    assert (m["matched"], m["late"], m["before_api_ns"]) == (2, 1, 2)
    assert m["calls"] == {"runtime": 4}
    assert m["api_ns"] == {"runtime": 10}


def test_duplicate_launch_does_not_inflate_gpu_counts(db):
    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (34,36,13,1)")
    m = analyze(db)
    assert (m["kernels"], m["matched"], m["late"]) == (4, 1, 0)


@pytest.mark.parametrize("sql", [
    "DELETE FROM NVTX_EVENTS", "DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME",
    "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL", "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET deviceId=1 WHERE start=10",
])
def test_reject_bad_capture(db, sql):
    db.execute(sql)
    with pytest.raises(ValueError):
        analyze(db)


def test_reports_independently_and_never_creates_files(db, tmp_path, capsys):
    path = tmp_path / "probe.sqlite"
    main([str(path)] * 2)
    assert capsys.readouterr().out.count("0.000031/token") == 2
    missing = tmp_path / "missing.sqlite"
    with pytest.raises(SystemExit):
        main([str(missing)])
    assert not missing.exists()
