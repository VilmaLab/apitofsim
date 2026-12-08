"""Resolve dataset-declared and geometry-derived structures during CSV import."""

import csv
import json
import re
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
from ase.formula import Formula
from molify import ase2networkx, rdkit2networkx
from molify.utils import bond_type_from_order
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from scipy.optimize import linear_sum_assignment


def validate_constituents(atoms, constituents, charge):
    counts = Counter()
    net_charge = 0
    for part in constituents:
        count = part["count"]
        if type(count) is not int or count < 1:
            raise ValueError("Expected a positive integer constituent count")
        if type(part["charge"]) is not int:
            raise ValueError("Expected an integer constituent charge")
        for symbol, amount in Formula(part["formula"]).count().items():
            counts[symbol] += amount * count
        net_charge += part["charge"] * count
    if counts != Counter(atoms.get_chemical_symbols()) or net_charge != charge:
        raise ValueError(
            "Constituents do not match the ASE atom counts and cluster charge"
        )


def fragment_formula(mol):
    return Formula.from_list([atom.GetSymbol() for atom in mol.GetAtoms()]).format(
        "hill"
    )


def editable_molecule(numbers):
    molecule = Chem.RWMol()
    for number in numbers:
        atom = Chem.Atom(int(number))
        atom.SetNoImplicit(True)
        molecule.AddAtom(atom)
    return molecule


def match_fragment(graph, reference):
    matcher = nx.isomorphism.GraphMatcher(
        graph,
        reference,
        node_match=lambda a, b: a["atomic_number"] == b["atomic_number"],
    )
    if matcher.is_isomorphic():
        return reference, matcher.mapping
    return None


def product_references(products):
    references = defaultdict(dict)
    for product in products:
        for fragment in Chem.GetMolFrags(product, asMols=True):
            smiles = Chem.MolToSmiles(fragment, isomericSmiles=False)
            references[fragment_formula(fragment)][smiles] = (
                Chem.GetFormalCharge(fragment),
                rdkit2networkx(fragment),
            )
    return references


def infer_structure(atoms, charge, templates, products=()):
    """Resolve atom-indexed bond orders and formal charges from ASE atoms."""
    if not len(atoms) or not np.isfinite(atoms.positions).all():
        raise ValueError("Expected a nonempty set of finite ASE coordinates")
    if charge is None:
        raise ValueError("Cluster charge is required")
    if len(atoms) == 1:
        return {"bonds": [], "formal_charges": [charge]}
    graph = ase2networkx(atoms)
    bonds = []
    formal_charges = [0] * len(atoms)
    unmatched = []

    def apply_reference(fragment, match):
        reference, mapping = match
        for i, j in fragment.edges:
            bonds.append((i, j, reference[mapping[i]][mapping[j]]["bond_order"]))
        for i in fragment:
            formal_charges[i] = reference.nodes[mapping[i]]["charge"]

    for indices in nx.connected_components(graph):
        formula = atoms[sorted(indices)].get_chemical_formula()
        fragment = graph.subgraph(indices)
        matches = [
            match
            for reference in templates.get(formula, ())
            if (match := match_fragment(fragment, reference))
        ]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous templates for fragment {formula}")
        if matches:
            apply_reference(fragment, matches[0])
        else:
            unmatched.append((sorted(indices), formula))

    remaining_charge = charge - sum(formal_charges)
    if unmatched and products:
        references = product_references(products)
        matches = [
            [
                (q, match)
                for q, reference in references[formula].values()
                if (len(unmatched) > 1 or q == remaining_charge)
                and (match := match_fragment(graph.subgraph(indices), reference))
            ]
            for indices, formula in unmatched
        ]
        if all(len(options) == 1 for options in matches) and (
            sum(options[0][0] for options in matches) == remaining_charge
        ):
            for (indices, _), options in zip(unmatched, matches, strict=True):
                apply_reference(graph.subgraph(indices), options[0][1])
            unmatched = []
            remaining_charge = 0

    if remaining_charge and len(unmatched) > 1:
        raise ValueError("Cannot assign the remaining charge to a unique fragment")
    for indices, _ in unmatched:
        fragment = editable_molecule(atoms.numbers[indices])
        indices_in_fragment = {i: local for local, i in enumerate(indices)}
        for i, j in graph.subgraph(indices).edges:
            fragment.AddBond(
                indices_in_fragment[i], indices_in_fragment[j], Chem.BondType.SINGLE
            )
        if len(indices) == 1:
            fragment.GetAtomWithIdx(0).SetFormalCharge(remaining_charge)
        else:
            rdDetermineBonds.DetermineBondOrders(
                fragment, charge=remaining_charge, embedChiral=False
            )
        for bond in fragment.GetBonds():
            i = indices[bond.GetBeginAtomIdx()]
            j = indices[bond.GetEndAtomIdx()]
            bonds.append((i, j, bond.GetBondTypeAsDouble()))
        for i, atom in zip(indices, fragment.GetAtoms(), strict=True):
            formal_charges[i] = atom.GetFormalCharge()

    return {
        "bonds": sorted((min(i, j), max(i, j), order) for i, j, order in bonds),
        "formal_charges": formal_charges,
    }


def molecule_from_structure(atoms, structure, charge):
    if not len(atoms) or not np.isfinite(atoms.positions).all():
        raise ValueError("Expected a nonempty set of finite ASE coordinates")
    formal_charges = structure["formal_charges"]
    if len(formal_charges) != len(atoms) or any(
        type(q) is not int for q in formal_charges
    ):
        raise ValueError("Expected one integer formal charge per ASE atom")
    if sum(formal_charges) != charge:
        raise ValueError(
            f"Formal charges sum to {sum(formal_charges)}, expected {charge}"
        )

    molecule = editable_molecule(atoms.numbers)
    for atom, formal_charge in zip(molecule.GetAtoms(), formal_charges, strict=True):
        atom.SetFormalCharge(formal_charge)
    for i, j, order in structure["bonds"]:
        if not (0 <= i < j < len(atoms)) or molecule.GetBondBetweenAtoms(i, j):
            raise ValueError(f"Invalid or duplicate bond ({i}, {j})")
        molecule.AddBond(i, j, bond_type_from_order(order))
    Chem.SanitizeMol(molecule)

    conformer = Chem.Conformer(len(atoms))
    for i, position in enumerate(atoms.positions):
        conformer.SetAtomPosition(i, position)
    molecule.AddConformer(conformer, assignId=True)
    Chem.AssignStereochemistryFrom3D(molecule)
    return molecule


def indexed_csv(path, key):
    with path.open(newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            name = row[key]
            if not name or name in rows:
                raise ValueError(f"{path}: missing or duplicate {key} {name!r}")
            rows[name] = row
        return rows


def catalogue(path):
    parts = indexed_csv(path, "id")
    templates = defaultdict(list)
    known = {}
    for part in parts.values():
        part["charge"] = int(part["charge"])
        if part["smiles"]:
            mol = Chem.MolFromSmiles(part["smiles"])
            if mol is None:
                raise ValueError(f"Invalid catalogue SMILES for {part['id']}")
            mol = Chem.AddHs(mol)
            formula = fragment_formula(mol)
            if (
                formula != Formula(part["formula"]).format("hill")
                or Chem.GetFormalCharge(mol) != part["charge"]
            ):
                raise ValueError(f"Catalogue structure disagrees with {part['id']}")
            templates[formula].append(rdkit2networkx(mol))
            known[Chem.MolToSmiles(Chem.RemoveHs(mol))] = part
    return parts, templates, known


def composition(expression, parts):
    entries = []
    for term in expression.split("+"):
        match = re.fullmatch(r"([1-9]\d*)\*([\w-]+)", term.strip())
        if not match or match[2] not in parts:
            raise ValueError(f"Invalid constituent term {term!r}")
        entries.append({**parts[match[2]], "count": int(match[1])})
    return entries


def fragment_labels(mol, known):
    labels = {}
    for frag in Chem.GetMolFrags(mol, asMols=True):
        smiles = Chem.MolToSmiles(Chem.RemoveHs(frag))
        if smiles not in labels:
            labels[smiles] = {
                **known.get(
                    smiles,
                    {
                        "formula": fragment_formula(frag),
                        "charge": Chem.GetFormalCharge(frag),
                        "common_name": "",
                        "smiles": smiles,
                    },
                ),
                "count": 0,
            }
        labels[smiles]["count"] += 1
    return list(labels.values())


def record(mol, labels, method, mapping=None, mapping_method=None):
    graph = Chem.Mol(mol)
    graph.RemoveAllConformers()
    return dict(
        graph=Chem.MolToMolBlock(graph),
        constituents=labels,
        provenance=dict(method=method, mapping=mapping_method),
        atom_map=mapping,
    )


def validate_map(mapping, atoms, mol):
    if (
        len(mapping) != mol.GetNumAtoms()
        or any(type(i) is not int for i in mapping)
        or sorted(mapping) != list(range(len(atoms)))
        or any(
            atoms.numbers[j] != a.GetAtomicNum()
            for j, a in zip(mapping, mol.GetAtoms(), strict=True)
        )
    ):
        raise ValueError("Atom map must be an element-preserving permutation")
    return mapping


def nominal_mapping(mol, atoms, allow_proximity):
    nominal = rdkit2networkx(mol)
    observed = ase2networkx(atoms)
    elements = nx.isomorphism.categorical_node_match("atomic_number", None)
    matcher = nx.isomorphism.GraphMatcher(nominal, observed, node_match=elements)
    if matcher.is_isomorphic():
        return [matcher.mapping[i] for i in range(len(atoms))], "whole fragments"
    if not allow_proximity:
        return None, None
    # Compare heavy-atom skeletons. Cost each candidate by the proximity of the
    # H atoms required by the nominal constituent, then assign each H once.
    parents = {
        a.GetIdx(): a.GetNeighbors()[0].GetIdx()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 1 and a.GetDegree() == 1
    }
    hs = np.flatnonzero(atoms.numbers == 1)
    if len(parents) != len(hs):
        return None, None
    distances = atoms.get_all_distances()[:, hs]

    def skeletons(graph):
        heavy = graph.subgraph(
            [i for i in graph if graph.nodes[i]["atomic_number"] != 1]
        )
        return [heavy.subgraph(ids) for ids in nx.connected_components(heavy)]

    parts, fragments = skeletons(nominal), skeletons(observed)
    if len(parts) != len(fragments):
        return None, None
    counts = Counter(parents.values())
    costs = np.full((len(parts), len(parts)), np.inf)
    mappings = {}
    for i, part in enumerate(parts):
        for j, fragment in enumerate(fragments):
            matcher = nx.isomorphism.GraphMatcher(part, fragment, node_match=elements)
            for mapping in matcher.isomorphisms_iter():
                cost = sum(
                    np.sort(distances[g])[: counts[t]].sum() for t, g in mapping.items()
                )
                if cost < costs[i, j]:
                    costs[i, j] = cost
                    mappings[i, j] = mapping
    try:
        pairs = linear_sum_assignment(costs)
    except ValueError:
        return None, None
    mapping = {}
    for i, j in zip(*pairs, strict=True):
        mapping.update(mappings[i, j])
    slots = list(parents)
    if slots:
        sites = np.array([mapping[parents[h]] for h in slots])
        costs = distances[sites]
        rows, cols = linear_sum_assignment(costs)
        best = costs[rows, cols].sum()
        # Equivalent H slots on the same parent are interchangeable. If an
        # equally good solution changes an H's parent, leave the map unresolved.
        for i, j in zip(rows, cols, strict=True):
            alternate = costs.copy()
            alternate[sites == sites[i], j] = np.inf
            try:
                other = linear_sum_assignment(alternate)
            except ValueError:
                continue
            if np.isclose(alternate[other].sum(), best, rtol=0, atol=1e-6):
                return None, None
        for i, j in zip(rows, cols, strict=True):
            mapping[slots[i]] = int(hs[j])
    return [mapping[i] for i in range(len(atoms))], "proximity"


def prepare_annotations(clusters, pathways, config, base):
    parts, templates, known = catalogue(base / config["molecules"])
    rows = indexed_csv(base / config["annotations"], "name")
    if clusters.keys() != rows.keys():
        raise ValueError(
            f"Cluster annotation names differ: {sorted(clusters.keys() ^ rows.keys())}"
        )
    products = defaultdict(set)
    for row in pathways.itertuples():
        products[row.parent].update((row.product1, row.product2))
    resolved = {}
    for name in sorted(
        clusters, key=lambda n: len(clusters[n]["particle"].get("ase", ()))
    ):
        try:
            row = rows[name]
            particle = clusters[name]["particle"]
            charge = int(particle["charge"])
            atoms = particle.get("ase")
            labels = (
                composition(row["composition"], parts) if row.get("composition") else []
            )
            if labels:
                if sum(p["count"] * p["charge"] for p in labels) != charge:
                    raise ValueError("Declared charge disagrees with cluster")
                if atoms is not None:
                    validate_constituents(atoms, labels, charge)
            variant = {}
            for column, kind in config.get("variants", {}).items():
                if value := row[column]:
                    if kind == "string":
                        variant[column] = value
                    else:
                        value = json.loads(value)
                        if (
                            type(value)
                            not in {"number": (int, float), "boolean": (bool,)}[kind]
                        ):
                            raise ValueError(f"Invalid {kind} for {column}")
                        variant[column] = value
            structures = {}
            if labels and all(p["smiles"] for p in labels):
                mol = Chem.AddHs(
                    Chem.MolFromSmiles(
                        ".".join(p["smiles"] for p in labels for _ in range(p["count"]))
                    )
                )
                mapping = method = None
                if atoms is not None:
                    if row.get("nominal_atom_map"):
                        mapping = json.loads(
                            (base / row["nominal_atom_map"]).read_text()
                        )
                        method = "supplied"
                    else:
                        mapping, method = nominal_mapping(
                            mol, atoms, config.get("allow_proximity", False)
                        )
                    if mapping is not None:
                        validate_map(mapping, atoms, mol)
                structures["constituents"] = record(
                    mol, labels, "catalogue", mapping, method
                )
            if atoms is not None and (
                row.get("source_structure") or config.get("infer_geometry", False)
            ):
                if row.get("source_structure"):
                    mol = Chem.MolFromMolFile(
                        str(base / row["source_structure"]), removeHs=False
                    )
                    if mol is None:
                        raise ValueError("Invalid source structure")
                    validate_map(list(range(len(atoms))), atoms, mol)
                    if not np.allclose(
                        mol.GetConformer().GetPositions(),
                        atoms.positions,
                        atol=1e-4,
                        rtol=0,
                    ):
                        raise ValueError(
                            "Source structure coordinates disagree with cluster atom order"
                        )
                    method = "supplied"
                else:
                    refs = [
                        resolved[n] for n in sorted(products[name]) if n in resolved
                    ]
                    structure = infer_structure(atoms, charge, templates, refs)
                    mol = molecule_from_structure(atoms, structure, charge)
                    method = "geometry inference"
                frag_labels = fragment_labels(mol, known)
                validate_constituents(atoms, frag_labels, charge)
                resolved[name] = mol
                structures["geometry"] = record(
                    mol, frag_labels, method, list(range(len(atoms))), "identity"
                )
            clusters[name]["annotation"] = {"constituents": labels, "variant": variant}
            clusters[name]["structures"] = structures
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Cluster {name}: {exc}") from exc
