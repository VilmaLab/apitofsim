import json
import os
from pathlib import Path
from shutil import copyfile, copytree

import pytest
from apitofsim.workflow.db import ClusterDatabase
from apitofsim.workflow.ingest import ingest_tree
from tomlkit import parse


def pathway_segment(kind, data_dir):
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

    return base, segment


@pytest.mark.parametrize("kind", ["csv", "legacy_glob"])
def test_pathways_metadata(kind):
    base, segment = pathway_segment(kind, Path(os.environ["DATA_DIR"]).resolve())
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


@pytest.mark.parametrize("kind", ["csv", "legacy_glob"])
def test_include_full_qc_source(kind, tmp_path):
    data_dir = Path(os.environ["DATA_DIR"]).resolve()
    if kind == "csv":
        base, segment = pathway_segment(kind, data_dir)
        source_prefixes = {
            name: base / prefix
            for name, prefix in (
                line.split(",")
                for line in (base / "clusters.csv").read_text().splitlines()[1:]
            )
        }
    else:
        # Legacy DAT inputs supply the cluster quantities; add real QC files
        # as supplementary sources to test their provenance.
        base = tmp_path / "raw"
        copytree(data_dir / "raw", base)
        _, segment = pathway_segment(kind, tmp_path)
        source_prefixes = {
            name: base / name for name in segment["clusters"]["sources"]["map"]
        }
        for prefix in source_prefixes.values():
            for ext in (".out", ".log"):
                copyfile(
                    data_dir / "besel" / "negative" / ("1A_2SA" + ext),
                    prefix.with_suffix(ext),
                )
        segment["clusters"]["sources"]["orca"] = {"append_to_common_prefix": ".out"}
        segment["clusters"]["sources"]["gaussian"] = {"append_to_common_prefix": ".log"}

    # Source names are configurable independently of their parser types.
    segment["clusters"]["sources"]["orca_copy"] = {
        "type": "orca",
        "append_to_common_prefix": ".out",
    }
    with ClusterDatabase(str(tmp_path / "db"), ase=(kind == "csv")) as db:
        db.create_tables()
        ingest_tree(db, segment, base)
        segment["include_full_qc_source"] = False
        segment["prefix"] = "disabled_"
        ingest_tree(db, segment, base)
        segment["include_full_qc_source"] = True
        segment["prefix"] = "enabled_"
        ingest_tree(db, segment, base)
        rows = dict(
            db.db.execute("select common_name, import_info from cluster").fetchall()
        )
        assert len(rows) == len(source_prefixes) * 3
        for name, prefix in source_prefixes.items():
            original = json.loads(rows[name])
            disabled = json.loads(rows["disabled_" + name])
            enabled = json.loads(rows["enabled_" + name])
            assert disabled == original
            for source, values in enabled["sources"].items():
                assert "src" not in original["sources"][source]
                if source in ("orca", "orca_copy", "gaussian"):
                    ext = ".log" if source == "gaussian" else ".out"
                    assert values.pop("src") == prefix.with_suffix(ext).read_text()
                else:
                    assert "src" not in values
            assert enabled == original
