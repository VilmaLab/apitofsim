import os
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest
from apitofsim.workflow import ClusterDatabase, ingest_tree
from apitofsim.workflow.structures import (
    cluster_annotations,
    cluster_structures,
    structure_molecule,
)
from tomlkit import parse

pytest.importorskip("molify")


def test_csv_import_and_coordinate_modes(tmp_path):
    base = tmp_path / "input"
    copytree(Path(os.environ["DATA_DIR"]) / "besel", base)
    segment = parse((base / "config.toml").read_text())["pathways"][0]
    segment["clusters"]["structures"] = {
        "molecules": "molecules.csv",
        "annotations": "annotations.csv",
        "infer_geometry": True,
        "allow_proximity": True,
    }
    (base / "molecules.csv").write_text(
        "id,common_name,formula,charge,smiles\n"
        "B,bisulfate,HSO4,-1,O=S(=O)([O-])O\nA,acid,H2SO4,0,O=S(=O)(O)O\n"
        "N,ammonia,NH3,0,N\nP,ammonium,NH4,1,[NH4+]\n"
    )
    (base / "annotations.csv").write_text(
        "name,composition\n1A_2SA_negative,1*B+1*A+1*N\n1A_1SA_negative,1*B+1*N\n"
        "1SA_negative,1*B\n2SA_negative,1*A+1*B\n1SA_neutral,1*A\n"
        "1A_1SA_neutral,1*A+1*N\n1A_neutral,1*N\n"
    )
    with ClusterDatabase(tmp_path / "structures", ase=True) as db:
        db.create_tables()
        ingest_tree(db, segment, base)
        records = cluster_annotations(db.db)
        i = next(i for i, item in records.items() if item["name"] == "1A_2SA_negative")
        graphs = cluster_structures(db.db, i)
        assert graphs.keys() == {"geometry", "constituents"}
        assert records[i]["constituents"][0]["common_name"] == "bisulfate"
        for graph in graphs.values():
            atoms = db.ase_db.get(graph["ase_id"]).toatoms()
            cluster = structure_molecule(graph, "cluster", atoms)
            generated = structure_molecule(graph, "molecule")
            np.testing.assert_equal(
                cluster.GetConformer().GetPositions(),
                atoms.positions[graph["atom_map"]],
            )
            assert cluster.GetNumBonds() == generated.GetNumBonds()
        assert db.ase_db.count() == len(records)
