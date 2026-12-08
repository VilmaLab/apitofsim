import json

import numpy
from pint import get_application_registry

from .db import ClusterDatabase

ureg = get_application_registry()


def to_kelvin_safe(x):
    if numpy.isfinite(x.magnitude) and x.magnitude != 0.0:
        return x.to("K").magnitude
    else:
        return 0.0


def process_temperatures(temperatures):
    if temperatures is None:
        return None
    else:
        return numpy.array([to_kelvin_safe(x) for x in temperatures])


def insert_parsed_pathway(db, pathway, *, prefix=None, metadata=None):
    from apitofsim.config import dump_to_raw

    ids = []
    for particle_info in pathway:
        name = particle_info["name"]
        if prefix is not None:
            name = prefix + name
        if metadata is not None:
            particle_info = {**particle_info, "import_metadata": metadata}
        particle_info = particle_info.copy()
        annotation = particle_info.pop("annotation", None)
        structures = particle_info.pop("structures", {})
        combined = particle_info["particle"]
        with ureg.context("boltzmann", "spectroscopy"):
            inserted, cluster_id = db.insert_cluster(
                name,
                combined["atomic_mass"].to("amu").magnitude,
                combined["charge"],
                combined["electronic_energy"].to("hartree").magnitude,
                process_temperatures(combined["rotational_temperatures"]),
                process_temperatures(combined["vibrational_temperatures"]),
                dump_to_raw(particle_info).decode("utf-8"),
                allow_duplicates=True,
            )
            if inserted and "ase" in combined:
                db.insert_ase(cluster_id, combined["ase"])
            if annotation is not None:
                store_annotations(
                    db,
                    cluster_id,
                    inserted,
                    annotation,
                    structures,
                    combined.get("ase"),
                )
            ids.append(cluster_id)
    db.insert_pathway(*ids)


def store_annotations(db, cluster_id, inserted, annotation, structures, atoms):
    from .structures import cluster_structures

    if not inserted:
        row = db.db.execute(
            "select constituents, variant from cluster_annotation where cluster_id=?",
            [cluster_id],
        ).fetchone()
        stored = cluster_structures(db.db, cluster_id)
        if (
            row is None
            or [json.loads(v) for v in row]
            != [annotation["constituents"], annotation["variant"]]
            or {
                basis: {k: v for k, v in graph.items() if k != "ase_id"}
                for basis, graph in stored.items()
            }
            != structures
        ):
            raise ValueError(
                f"Conflicting structure annotations for cluster {cluster_id}"
            )
        if atoms is not None:
            ase_id = db.db.execute(
                "select ase_mol_id from cluster where id=?", [cluster_id]
            ).fetchone()[0]
            existing = db.ase_db.get(ase_id)
            if not numpy.array_equal(
                existing.positions, atoms.positions
            ) or not numpy.array_equal(existing.numbers, atoms.numbers):
                raise ValueError(f"Conflicting geometry for cluster {cluster_id}")
        return
    db.db.execute(
        "insert into cluster_annotation values (?, ?, ?)",
        [
            cluster_id,
            json.dumps(annotation["constituents"]),
            json.dumps(annotation["variant"]),
        ],
    )
    for basis, graph in structures.items():
        ase_id = None
        if graph["atom_map"] is not None:
            ase_id = db.db.execute(
                "select ase_mol_id from cluster where id=?", [cluster_id]
            ).fetchone()[0]
        db.db.execute(
            "insert into cluster_structure values (?, ?, ?, ?, ?, ?, ?)",
            [
                cluster_id,
                basis,
                graph["graph"],
                json.dumps(graph["constituents"]),
                json.dumps(graph["provenance"]),
                ase_id,
                graph["atom_map"],
            ],
        )


def ingest_legacy_one(
    db: ClusterDatabase,
    filename,
    clusters,
    prefix=None,
    path_base=None,
    *,
    include_full_qc_source=False,
):
    from apitofsim.ingest.legacy import parse_legacy_one

    pathway = parse_legacy_one(
        filename,
        clusters,
        path_base=path_base,
        include_full_qc_source=include_full_qc_source,
    )
    insert_parsed_pathway(db, pathway, prefix=prefix)


def ingest_tree(
    db: ClusterDatabase, pathways, path_base, descriptor=None, ingest_ase=None
):
    """
    Ingest a tree of fragmentation pathways into the database.

     * `pathways` can be a list or single element, and matches the configuration

     * `path_base` is used to resolve relative paths in the config

     * `descriptor` is used in case the config is parsed from TOML,
       to provide line numbers for errors,
       and so not typically used outside apitofsim itself.

     * `ingest_ase` is a boolean that controls whether to ingest ASE information.
       By default, it will be be true iff you pass a `ClusterDatabase`.
    """
    if ingest_ase is None:
        ingest_ase = db.ase_db is not None

    if isinstance(pathways, list):
        for idx, pathways_segment in enumerate(pathways):
            ingest_tree(
                db,
                pathways_segment,
                path_base,
                (descriptor, idx),
                ingest_ase=ingest_ase,
            )
        return
    metadata = pathways.get("metadata")
    if metadata is not None:
        from tomlkit.items import Item

        if isinstance(metadata, Item):
            metadata = metadata.unwrap()
        if not isinstance(metadata, dict):
            raise ValueError("pathways.metadata must be a dictionary")
    include_full_qc_source = pathways.get("include_full_qc_source", False)
    if pathways["type"] == "legacy_glob":
        if ingest_ase:
            raise ValueError(
                "Legacy glob pathway ingestion does not support ASE ingestion (ingest_ase=True)"
            )
        from apitofsim.ingest.legacy import parse_legacy_tree

        for pathway in parse_legacy_tree(
            pathways["path"],
            pathways["clusters"],
            path_base,
            include_full_qc_source=include_full_qc_source,
        ):
            insert_parsed_pathway(
                db, pathway, prefix=pathways.get("prefix"), metadata=metadata
            )
    elif pathways["type"] == "csv":
        from apitofsim.ingest.csv import parse_csv_tree

        clusters_path = path_base / pathways["clusters_path"]
        current_path_base = clusters_path.parent

        for pathway in parse_csv_tree(
            path_base / pathways["pathways_path"],
            clusters_path,
            pathways["clusters"],
            current_path_base,
            descriptor=descriptor,
            ingest_ase=ingest_ase,
            include_full_qc_source=include_full_qc_source,
        ):
            insert_parsed_pathway(
                db, pathway, prefix=pathways.get("prefix"), metadata=metadata
            )
