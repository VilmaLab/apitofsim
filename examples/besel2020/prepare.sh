#!/bin/bash
set -euo pipefail

python generate_annotations.py besel2020/clusters.csv besel2020/annotations.csv
apitofsim db prepare create -w config.toml database.apitofsim
