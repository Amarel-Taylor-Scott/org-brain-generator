"""Tests for the synthetic virtual-enterprise fleet generator."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from org_brain_generator.virtual_org_factory import (
    build_virtual_org_fleet,
    export_sharded_drive_packs,
    export_virtual_drive_tree,
    run_contention_benchmark,
)


def test_build_fleet_export_tree_shards_and_benchmark(tmp_path: Path) -> None:
    db_path = tmp_path / "fleet.sqlite"
    receipt = build_virtual_org_fleet(db_path, count=25, seed=12345)
    assert receipt["orgs_total"] == 25
    assert receipt["employees_total"] >= 150
    assert receipt["workstations_total"] >= receipt["employees_total"]
    assert receipt["seeded_contradictions_total"] >= 50
    assert receipt["aligned_controls_total"] == 25
    assert receipt["saas_systems_per_org"] == 10
    assert receipt["system_dumps_per_org"] == 4
    assert receipt["virtual_drives_per_org"] == 3

    shards = export_sharded_drive_packs(db_path, tmp_path / "shards", shard_size=10)
    assert shards["shard_count"] == 3
    assert shards["total_orgs_packed"] == 25
    first_tar = tmp_path / "shards" / shards["shards"][0]["shard"]
    with tarfile.open(first_tar, "r:gz") as tf:
        names = tf.getnames()
        assert any("03_SaaS_Systems/crm_pipeline/accounts_snapshot.csv" in n for n in names)
        assert any("04_System_Dumps/queue_depth_dump.csv" in n for n in names)
        assert any("05_Virtual_Drives/exec_drive/DRIVE_INDEX.json" in n for n in names)
        assert any("06_Seeded_Contradictions/ground_truth_contradictions.json" in n for n in names)
        assert any("07_Question_Set_Bindings/analog_answers_fixture.json" in n for n in names)

    import sqlite3

    conn = sqlite3.connect(str(db_path))
    try:
        one_id = conn.execute("SELECT org_id FROM virtual_orgs ORDER BY seq_index LIMIT 1").fetchone()[0]
    finally:
        conn.close()
    tree = export_virtual_drive_tree(db_path, one_id, tmp_path / "tree")
    assert tree["files_written"] >= 20
    manifest = json.loads((Path(tree["out_dir"]) / "00_Governance_And_Ontology" / "ORG_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is True

    bench = run_contention_benchmark(db_path)
    assert bench["orgs_evaluated"] == 25
    assert bench["recall_pct"] == 100.0
    assert bench["precision_pct"] == 100.0
