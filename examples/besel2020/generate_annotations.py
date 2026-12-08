"""Generate nominal annotations from Besel's A/SA and charge naming convention."""

import argparse
import csv
import re
from pathlib import Path

from apitofsim.ingest.annotations import write_annotations


def describe(name):
    match = re.fullmatch(
        r"(?:(\d+)A_)?(?:(\d+)SA_)?(?:(qh|T\d+|withoutSymmetry)_)?(neutral|negative|positive)",
        name,
    )
    if not match:
        raise ValueError(f"Unknown Besel name {name!r}")
    ammonia, acid = (int(value or 0) for value in match.groups()[:2])
    if match[4] == "positive":
        counts = {"ammonium": 1, "ammonia": ammonia - 1, "acid": acid}
    else:
        bisulfate = int(match[4] == "negative")
        counts = {"bisulfate": bisulfate, "acid": acid - bisulfate, "ammonia": ammonia}
    if min(counts.values()) < 0 or not sum(counts.values()):
        raise ValueError(f"Invalid composition for {name!r}")
    label = match[3] or ""
    return {
        "composition": "+".join(f"{n}*{key}" for key, n in counts.items() if n),
        "label": "Without symmetry" if label == "withoutSymmetry" else label,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clusters", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (
        args.clusters.open(newline="") as src,
        args.output.open("w", newline="") as out,
    ):
        names = (row["name"] for row in csv.DictReader(src))
        write_annotations(out, names, describe, ["label"])
