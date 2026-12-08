"""Generate nominal annotations from Besel's A/SA and charge naming convention."""

import argparse
import csv
import re
from collections import Counter

from apitofsim.ingest.annotations import write_annotations


def describe(name):
    match = re.fullmatch(r"(?:(\d+)A_)?(?:(\d+)SA_)?(neutral|negative)", name)
    if not match:
        raise ValueError(f"Unknown Besel name {name!r}")
    ammonia, acid = (int(value or 0) for value in match.groups()[:2])
    counts = Counter(bisulfate=int(match[3] == "negative"), ammonia=ammonia)
    counts["acid"] = acid - counts["bisulfate"]
    if min(counts.values()) < 0 or not sum(counts.values()):
        raise ValueError(f"Invalid composition for {name!r}")
    return {"composition": "+".join(f"{n}*{key}" for key, n in counts.items() if n)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clusters", type=argparse.FileType("r"))
    parser.add_argument("output", type=argparse.FileType("w"))
    args = parser.parse_args()
    with args.clusters, args.output:
        names = (row["name"] for row in csv.DictReader(args.clusters))
        write_annotations(args.output, names, describe)
