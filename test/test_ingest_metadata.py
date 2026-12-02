import json
import os
from pathlib import Path

import pytest
from apitofsim.workflow.db import ClusterDatabase
from apitofsim.workflow.ingest import ingest_tree
from tomlkit import parse


@pytest.mark.parametrize("kind", ["csv", "legacy_glob"])
def test_pathways_metadata(kind):
    data_dir = Path(os.environ["DATA_DIR"]).resolve()
    if kind == "csv":
        base = data_dir / "besel"
        segment = parse((base / "config.toml").read_text())["pathways"][0]
    else:
        base = data_dir / "raw"
        segment = parse(
            """
type = "legacy_glob"
[clusters]
default_source = "dat"
charge = "map"
[clusters.sources.dat]
[clusters.sources.map]
"1ABisopooh1brd1w-1100001000_1_129" = { charge = -1 }
"1ABisopooh1w-1010000_7_18-str7-str7" = { charge = 0 }
"1brd-1000_1_0" = { charge = -1 }
"""
        )
        segment["path"] = str(base / "config.in")

    metadata = {"dataset": "example", "nested": {"flags": [True, False]}, "version": 1}
    with ClusterDatabase(":memory:") as db:
        db.create_tables()
        ingest_tree(db, segment, base)
        segment["metadata"] = metadata
        segment["prefix"] = "tagged_"
        ingest_tree(db, segment, base)
        segment["metadata"] = {}
        segment["prefix"] = "empty_"
        ingest_tree(db, segment, base)
        rows = db.db.execute("select common_name, import_info from cluster").fetchall()
        assert rows
        for name, info in rows:
            info = json.loads(info)
            assert "particle" in info
            if name.startswith("tagged_"):
                assert info["import_metadata"] == metadata
            elif name.startswith("empty_"):
                assert info["import_metadata"] == {}
            else:
                assert "import_metadata" not in info
        assert sum(name.startswith("tagged_") for name, _ in rows) * 3 == len(rows)
