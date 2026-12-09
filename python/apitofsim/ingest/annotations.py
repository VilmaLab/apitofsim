"""Generate reviewable composition annotations from names or isolated geometries."""

import argparse
import csv
from collections import Counter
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


# Absolute tolerance for composition ties, in square angstroms.
SCORE_TOLERANCE = 1e-8


def combination_score(combination, options, atom_count):
    """Minimum squared error for disjoint placements covering every cluster atom."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    copies = Counter(combination)
    costs = []
    row_indices = []
    column_starts = [0]
    for species_row, (species, count) in enumerate(copies.items(), start=atom_count):
        if len(options[species]) < count:
            return np.inf
        # A binary column selects one placement. It covers its cluster atoms
        # and contributes one copy to the row for its species.
        for mask, cost in options[species].items():
            while mask:
                bit = mask & -mask
                row_indices.append(bit.bit_length() - 1)
                mask ^= bit
            row_indices.append(species_row)
            column_starts.append(len(row_indices))
            costs.append(cost)

    totals = [1] * atom_count + list(copies.values())
    matrix = csc_matrix(
        (np.ones(len(row_indices)), row_indices, column_starts),
        shape=(len(totals), len(costs)),
    )
    errors = np.asarray(costs)
    # Use tie-tolerance units so absolute solver tolerances are small relative
    # to the differences the matcher needs to distinguish.
    result = milp(
        errors / SCORE_TOLERANCE,
        integrality=np.ones(len(costs)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, totals, totals),
        options={"mip_rel_gap": 0.0},
    )
    if result.status == 2:  # No exact cover at the current placement budget.
        return np.inf
    if not result.success:
        raise RuntimeError(f"Could not optimize molecule placements: {result.message}")
    return float(errors[result.x > 0.5].sum())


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

        def expression(c):
            return "+".join(f"{n}*{self.parts[i]['id']}" for i, n in Counter(c).items())

        if len(candidates) == 1:
            return expression(candidates[0]), None

        needed = sorted({i for c in candidates for i in c})
        for i in needed:
            if i not in self.references:
                self.references[i] = reference_atoms(self.parts[i], self.directory)
        missing = [self.parts[i]["id"] for i in needed if self.references[i] is None]
        if missing:
            return "", "missing reference coordinates for " + ", ".join(missing)
        distances = atoms.get_all_distances()
        budget = 0.02 * len(atoms)
        while True:
            options = {
                i: placements(self.references[i], atoms, distances, budget)
                for i in needed
            }
            scores = [combination_score(c, options, len(atoms)) for c in candidates]
            best = min(scores)
            if best + SCORE_TOLERANCE <= budget:
                break
            budget *= 2

        winners = [
            expression(c)
            for c, s in zip(candidates, scores, strict=True)
            if s <= best + SCORE_TOLERANCE
        ]
        if len(winners) > 1:
            return "", "tied compositions: " + ", ".join(winners)
        return winners[0], None
