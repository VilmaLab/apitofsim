from collections import Counter, defaultdict
from itertools import combinations, combinations_with_replacement
from typing import List, Optional, Tuple

from ase import Atoms


def atoms_to_counter(atoms: Atoms) -> Counter[str]:
    """Convert an Atoms object to a Counter of element symbols."""
    return Counter(atoms.get_chemical_symbols())


def generate_common_names(paths):
    result = {}
    level = 0
    while 1:
        for path in paths:
            name = path.stem
            for i in range(level):
                try:
                    name += "_" + path.parents[i].stem
                except IndexError:
                    raise ValueError(
                        f"Failed to generate unique common name for {path}, ran out of disambiguating parent directories"
                    )
            if name in result:
                result.clear()
                level += 1
                break
            result[name] = path
        else:
            break
    return result


def _pair_sums(counters, pairs):
    for i, j in pairs:
        yield i, j, frozenset((counters[i] + counters[j]).items())


def find_molecule_combinations(target, charge, counters, charges, *, max_ions=1):
    """Yield multisets matching the elements and net charge with at most max_ions charged copies."""
    if type(max_ions) is not int or max_ions < 0:
        raise ValueError("max_ions must be a nonnegative integer")
    is_ion = [q != 0 for q in charges]
    eligible = [
        i
        for i, counts in enumerate(counters)
        if counts and counts <= target and is_ion[i] <= max_ions
    ]
    pairs = defaultdict(list)
    for i, j, signature in _pair_sums(
        counters, combinations_with_replacement(eligible, 2)
    ):
        ions = is_ion[i] + is_ion[j]
        if ions <= max_ions:
            pairs[signature, charges[i] + charges[j]].append((i, j, ions))
    for i in eligible:
        if counters[i] == target and charges[i] == charge:
            yield (i,)

    def visit(remaining, q, first, ions_left):
        for i, j, ions in pairs.get((frozenset(remaining.items()), q), ()):
            if i >= first and ions <= ions_left:
                yield (i, j)
        for i in eligible:
            if i >= first and is_ion[i] <= ions_left and counters[i] < remaining:
                for tail in visit(
                    remaining - counters[i], q - charges[i], i, ions_left - is_ion[i]
                ):
                    yield (i, *tail)

    yield from visit(target, charge, 0, max_ions)


def find_combination_triples(
    counters: List[Counter[str]],
    charges: Optional[List[int]],
    allow_neutral_parents: bool = False,
) -> List[Tuple[int, int, int]]:
    """
    Given a list of Atoms objects, find all triples (i, j, k) of indices such
    that atoms_list[i] + atoms_list[j] has exactly the same atoms as
    atoms_list[k] (i.e. i and j are reactants that combine to form product k).

    Returns a list of (reactant_a_index, reactant_b_index, product_index)
    tuples. Each unordered pair {i, j} appears at most once per product k,
    with i < j.
    """
    # Build a lookup from a frozen counter (i.e. a composition signature)
    # to the list of indices that share that composition.
    # This lets us do O(1) product lookups instead of scanning the whole list.
    composition_to_indices: dict[frozenset[tuple[str, int]], list[int]] = defaultdict(
        list
    )
    for idx, c in enumerate(counters):
        key = frozenset(c.items())
        composition_to_indices[key].append(idx)

    results: List[Tuple[int, int, int]] = []

    # Enumerate all pairs of potential reactants
    for i, j, combined_key in _pair_sums(
        counters, combinations(range(len(counters)), 2)
    ):
        # Check whether any Atoms object in our list matches the combined
        # composition (those would be the products)
        for k in composition_to_indices.get(combined_key, []):
            if charges is not None:
                if (not allow_neutral_parents and charges[k] == 0) or (
                    charges[i] + charges[j] != charges[k]
                ):
                    continue
            results.append((i, j, k))

    return results


def viable_fragmentations(all_atoms, charges, allow_neutral_parents=False):
    counters = []
    for atoms in all_atoms:
        counters.append(atoms_to_counter(atoms))
    return find_combination_triples(counters, charges, allow_neutral_parents)
