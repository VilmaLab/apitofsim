import csv
import os
import runpy
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from apitofsim.cli import cli
from apitofsim.generate import find_molecule_combinations
from ase import Atoms
from click.testing import CliRunner

pytest.importorskip("molify")
from apitofsim.ingest.annotations import CatalogueMatcher, rigid_sse
from apitofsim.ingest.structures import catalogue


def test_catalogue_policy_and_override(tmp_path):
    path = tmp_path / "molecules.csv"
    path.write_text("id,common_name,formula,charge,smiles\nwater,aqua,H2O,0,O\n")
    assert set(catalogue(path)[0]) == {"water"}
    assert "bisulfate" in catalogue()[0]
    assert catalogue(None, False)[0] == {}
    parts, templates, known = catalogue(path, True)
    assert parts["bisulfate"]["charge"] == -1
    assert parts["water"]["common_name"] == known["O"]["common_name"] == "aqua"
    assert len(templates["H2O"]) == 1
    with pytest.raises(ValueError, match="include_well_known"):
        catalogue(None, "yes")


def test_max_ions_counts_charged_copies_before_fitting():
    counters = [Counter(S=1, O=4), Counter(Na=1), Counter(He=1)]
    charges = [-2, 1, 0]

    def combos(target, charge, **kwargs):
        return list(
            find_molecule_combinations(target, charge, counters, charges, **kwargs)
        )

    assert combos(counters[0], -2) == [(0,)]
    assert combos(counters[0], -2, max_ions=0) == []
    assert combos(counters[2], 0, max_ions=0) == [(2,)]
    salt = Counter(S=1, O=4, Na=2)
    assert combos(salt, 0, max_ions=2) == []
    assert combos(salt, 0, max_ions=3) == [(0, 1, 1)]
    assert combos(salt, 1, max_ions=3) == []


def test_unique_formula_only_composition_needs_no_geometry(tmp_path):
    path = tmp_path / "molecules.csv"
    path.write_text("id,common_name,formula,charge,smiles\nwater,water,H2O,0,\n")
    matcher = CatalogueMatcher(catalogue(path)[0], tmp_path)
    assert matcher.match(Atoms("H4O2"), 0) == ("2*water", None)
    assert not matcher.references


def test_minimum_over_assignments_and_repeated_copies(tmp_path):
    path = tmp_path / "molecules.csv"
    path.write_text(
        "id,common_name,formula,charge,smiles,xyz\n"
        "short,short,H2,0,,short.xyz\nlong,long,H2,0,,long.xyz\n"
    )
    for name, length in [("short", 0.7), ("long", 1.5)]:
        (tmp_path / f"{name}.xyz").write_text(f"2\n{name}\nH 0 0 0\nH {length} 0 0\n")
    parts = catalogue(path)[0]
    matcher = CatalogueMatcher(parts, tmp_path)
    # Three independently translated and rotated molecules, interleaved atom order.
    atoms = Atoms(
        "H6",
        positions=[
            [10, 4, 0],
            [1, 0, 0],
            [0, 12, 0],
            [1, 0.7, 0],
            [10, 4, 1.5],
            [0.7, 12, 0],
        ],
    )
    assert matcher.match(atoms, 0) == ("2*short+1*long", None)
    assert matcher.match(atoms, -1)[0] == ""
    parts["alias"] = {**parts["long"], "id": "alias"}
    result, diagnostic = CatalogueMatcher(parts, tmp_path).match(atoms, 0)
    assert result == "" and "tied compositions" in diagnostic
    parts["alias"].pop("xyz")
    assert "missing reference" in CatalogueMatcher(parts, tmp_path).match(atoms, 0)[1]


def test_rigid_fit_disallows_mirror_images():
    xyz = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3]])
    assert rigid_sse(xyz, xyz + 5) == pytest.approx(0)
    assert rigid_sse(xyz, xyz * [-1, 1, 1]) > 0.1


def test_generators_on_besel(tmp_path, monkeypatch):
    base = Path(os.environ["DATA_DIR"]) / "besel"
    output = tmp_path / "annotations.csv"
    args = [
        "generate",
        "annotations",
        str(base / "config.toml"),
        str(output),
        "--include-well-known-molecules",
        "true",
    ]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.exception
    with output.open() as stream:
        values = {row["name"]: row["composition"] for row in csv.DictReader(stream)}
    assert values["1A_1SA_neutral"] == "1*acid+1*ammonia"
    result = CliRunner().invoke(cli, [*args, "--max-ions", "2"])
    assert result.exit_code == 0, result.exception
    with output.open() as stream:
        values = {row["name"]: row["composition"] for row in csv.DictReader(stream)}
    assert len(values) == 7
    assert values["1A_1SA_neutral"] == "1*bisulfate+1*ammonium"
    example = Path(__file__).parents[1] / "examples/besel2020/generate_annotations.py"
    describe = runpy.run_path(str(example))["describe"]
    assert describe("2A_2SA_T248_positive") == {
        "composition": "1*ammonium+1*ammonia+2*acid",
        "label": "T248",
    }
    monkeypatch.setattr(
        sys, "argv", [str(example), str(base / "clusters.csv"), str(output)]
    )
    runpy.run_path(str(example), run_name="__main__")
    with output.open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["name", "composition", "label"]
        nominal = {row["name"]: row["composition"] for row in reader}
    assert nominal["1A_1SA_neutral"] == "1*acid+1*ammonia"
    assert nominal.keys() == values.keys()


def test_standalone_xyz_cli(tmp_path):
    (tmp_path / "geometry.xyz").write_text("1\nion\nBr 0 0 0\n")
    src = tmp_path / "clusters.csv"
    src.write_text("name,xyz,charge\nion,geometry.xyz,-1\nunknown,geometry.xyz,0\n")
    out = tmp_path / "out.csv"
    result = CliRunner().invoke(cli, ["generate", "annotations", str(src), str(out)])
    assert result.exit_code == 2
    assert "No molecules to match" in result.stderr
    molecules = tmp_path / "molecules.csv"
    molecules.write_text(
        "id,common_name,formula,charge,smiles\nbr,bromide,Br,-1,[Br-]\n"
    )
    result = CliRunner().invoke(
        cli,
        ["generate", "annotations", str(src), str(out), "--molecules", str(molecules)],
    )
    assert result.exit_code == 0, result.exception
    assert "unknown: no match" in result.stderr
    assert out.read_text().splitlines() == [
        "name,composition",
        "ion,1*br",
        "unknown,",
    ]
