"""Generate reviewable composition annotations from names or isolated geometries."""

import argparse
import csv
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.formula import Formula
from ase.io import read

from apitofsim.generate import atoms_to_counter, find_molecule_combinations


def write_annotations(stream, names, describe, variant_columns=()):
    """Call describe(name) for an ordered CSV mapping of composition and extra fields."""
    writer = csv.DictWriter(
        stream, fieldnames=["name", "composition", *variant_columns]
    )
    writer.writeheader()
    for name in names:
        writer.writerow({"name": name, **describe(name)})


def write_annotations_main(describe, variant_columns=()):
    """Read names from the clusters CSV and write annotations to the output CSV."""
    parser = argparse.ArgumentParser(description=write_annotations_main.__doc__)
    parser.add_argument("clusters", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (
        args.clusters.open(newline="") as src,
        args.output.open("w", newline="") as out,
    ):
        names = (row["name"] for row in csv.DictReader(src))
        write_annotations(out, names, describe, variant_columns)


def reference_atoms(part, directory):
    if part.get("xyz"):
        atoms = read(directory / part["xyz"], format="xyz")
        assert isinstance(atoms, Atoms)
        if atoms_to_counter(atoms) != Counter(Formula(part["formula"]).count()):
            raise ValueError(f"Reference XYZ disagrees with {part['id']}")
    elif part["smiles"]:
        from rdkit import Chem
        from rdkit.Chem import rdDistGeom

        mol = Chem.AddHs(Chem.MolFromSmiles(part["smiles"]))
        if rdDistGeom.EmbedMolecule(mol, randomSeed=42) != 0:
            raise ValueError(f"Could not embed {part['id']}")
        atoms = Atoms(
            [a.GetSymbol() for a in mol.GetAtoms()],
            positions=mol.GetConformer().GetPositions(),
        )
    else:
        return None
    if not np.isfinite(atoms.positions).all():
        raise ValueError(f"Nonfinite coordinates for {part['id']}")
    return atoms


def rigid_sse(reference, observed):
    """Least squared displacement after translation and a proper rotation."""
    x = reference - reference.mean(axis=0)
    y = observed - observed.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return float(np.square(x @ u @ vt - y).sum())


def placements(reference, atoms, distances, budget):
    """Lowest SSE per possible subset of cluster atoms within the search budget."""
    from scipy.spatial.distance import cdist

    numbers = atoms.numbers
    # Anchor rare elements first, then constrain the search with heavy atoms.
    order = sorted(
        range(len(reference)),
        key=lambda i: (
            np.count_nonzero(numbers == reference.numbers[i]),
            -reference.numbers[i],
        ),
    )
    positions = reference.positions[order]
    options = [np.flatnonzero(numbers == reference.numbers[i]).tolist() for i in order]
    ref_distances = cdist(positions, positions)
    scores = {}

    def assign(indices, mask, pair_error):
        k = len(indices)
        for j in options[k]:
            bit = 1 << j
            if mask & bit:
                continue
            error = pair_error
            if k:
                error += float(
                    np.square(ref_distances[k, :k] - distances[j, indices]).sum()
                )
            # Sum of squared pair-distance errors / n bounds the best rigid SSE
            # from below, even for this partial assignment of n atoms.
            if error > (k + 1) * budget:
                continue
            selected = [*indices, j]
            subset = mask | bit
            if len(selected) < len(reference):
                assign(selected, subset, error)
            else:
                score = rigid_sse(positions, atoms.positions[selected])
                if score <= budget and score < scores.get(subset, np.inf):
                    scores[subset] = score

    assign([], 0, 0.0)
    return scores


def combination_score(combination, options, budget):
    # For identical copies choose a single ordering of disjoint subsets.
    ordered = sorted(combination, key=lambda i: (len(options[i]), i))

    @cache
    def cover(k, used, previous):
        if k == len(ordered):
            return 0.0
        best = np.inf
        repeat = k + 1 < len(ordered) and ordered[k] == ordered[k + 1]
        for mask, score in options[ordered[k]].items():
            if mask > previous and not used & mask and score <= min(budget, best):
                best = min(
                    best, score + cover(k + 1, used | mask, mask if repeat else 0)
                )
        return best

    return cover(0, 0, 0)


class CatalogueMatcher:
    """Rank stoichiometric candidates by independent rigid molecule fits."""

    def __init__(self, parts, directory, *, max_ions=1):
        self.max_ions = max_ions
        self.parts = list(parts.values())
        self.counts = [Counter(Formula(p["formula"]).count()) for p in self.parts]
        self.charges = [p["charge"] for p in self.parts]
        self.directory = directory
        self.references = {}

    def match(self, atoms, charge):
        """Return one composition or a diagnostic explaining the unresolved row."""
        if not len(atoms) or not np.isfinite(atoms.positions).all():
            raise ValueError("Expected finite cluster coordinates")
        candidates = list(
            find_molecule_combinations(
                atoms_to_counter(atoms),
                charge,
                self.counts,
                self.charges,
                max_ions=self.max_ions,
            )
        )
        if not candidates:
            return (
                "",
                f"no match for formula and charge with at most {self.max_ions} ions",
            )
        needed = sorted({i for c in candidates for i in c})
        for i in needed:
            if i not in self.references:
                self.references[i] = reference_atoms(self.parts[i], self.directory)
        missing = [self.parts[i]["id"] for i in needed if self.references[i] is None]
        if missing:
            return "", "missing reference coordinates for " + ", ".join(missing)
        distances = atoms.get_all_distances()
        tolerance = 1e-8  # absolute SSE, square angstroms
        budget = 0.02 * len(atoms)
        while True:
            options = {
                i: placements(self.references[i], atoms, distances, budget)
                for i in needed
            }
            scores = [combination_score(c, options, budget) for c in candidates]
            best = min(scores)
            if best + tolerance <= budget:
                break
            budget *= 2

        def expression(c):
            return "+".join(f"{n}*{self.parts[i]['id']}" for i, n in Counter(c).items())

        winners = [
            expression(c)
            for c, s in zip(candidates, scores, strict=True)
            if s <= best + tolerance
        ]
        if len(winners) > 1:
            return "", "tied compositions: " + ", ".join(winners)
        return winners[0], None
