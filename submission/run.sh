#!/bin/bash
# JARVIS-Leaderboard contribution: reproduces all 7 c2db_stem .csv.zip files
# by running the full pipeline from scratch (see ../run.sh and ../README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
./run.sh
