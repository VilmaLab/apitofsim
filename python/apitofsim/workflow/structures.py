"""Read the two bond assignments independently of cluster coordinates."""

import json


def cluster_annotations(connection, ids=None):
    """Fetch small dataset labels without opening ASE or loading source files."""
    rows = connection.execute(
        """select c.id, c.common_name, a.constituents, a.variant,
                  json_extract_string(c.import_info, '$.import_metadata.name')
           from cluster c left join cluster_annotation a on a.cluster_id=c.id"""
        + (" where c.id = any(?)" if ids is not None else ""),
        [list(ids)] if ids is not None else [],
    ).fetchall()
    return {
        i: dict(
            name=name,
            constituents=json.loads(parts or "[]"),
            variant=json.loads(variant or "{}"),
            source=source,
        )
        for i, name, parts, variant, source in rows
    }


def cluster_structures(connection, cluster_id):
    return {
        basis: dict(
            graph=graph,
            constituents=json.loads(parts),
            provenance=json.loads(info),
            ase_id=ase_id,
            atom_map=mapping,
        )
        for basis, graph, parts, info, ase_id, mapping in connection.execute(
            "select basis, graph, constituents, provenance, ase_id, atom_map "
            "from cluster_structure where cluster_id=?",
            [cluster_id],
        ).fetchall()
    }


def structure_molecule(structure, coordinates, atoms=None):
    """Build an RDKit molecule using cluster coordinates or separated molecules."""
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom

    mol = Chem.MolFromMolBlock(structure["graph"], removeHs=False)
    mol.RemoveAllConformers()
    if coordinates == "cluster":
        mapping = structure["atom_map"]
        if atoms is None or mapping is None:
            raise ValueError("No mapping to cluster coordinates")
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i, j in enumerate(mapping):
            if mol.GetAtomWithIdx(i).GetAtomicNum() != atoms.numbers[j]:
                raise ValueError("Cluster coordinates disagree with mapped elements")
            conf.SetAtomPosition(i, atoms.positions[j])
    elif coordinates == "molecule":
        conf = Chem.Conformer(mol.GetNumAtoms())
        indices = []
        offset = 0.0
        for frag, ids in zip(
            Chem.GetMolFrags(mol, asMols=True, fragsMolAtomMapping=indices),
            indices,
            strict=True,
        ):
            if rdDistGeom.EmbedMolecule(frag, randomSeed=42) != 0:
                raise ValueError("Could not generate molecule coordinates")
            positions = frag.GetConformer().GetPositions()
            positions[:, 0] += offset - positions[:, 0].min()
            offset = positions[:, 0].max() + 3
            for i, point in zip(ids, positions, strict=True):
                conf.SetAtomPosition(i, point)
    else:
        raise ValueError(f"Unknown coordinates {coordinates!r}")
    mol.AddConformer(conf)
    return mol
