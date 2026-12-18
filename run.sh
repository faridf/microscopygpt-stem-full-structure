#!/usr/bin/env bash
# Reproduce the full 2D crystal structure reconstruction (all 7 JARVIS-Leaderboard c2db_stem benchmarks) from scratch.
#   ./run.sh                                   # creates .venv, installs requirements, downloads data, runs pipeline
#   PYTHON_BIN=/path/to/python ./run.sh        # use an existing Python environment instead
set -euo pipefail
cd "$(dirname "$0")"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
  echo "[run.sh] using PYTHON_BIN=$PY"
else
  if [[ ! -x .venv/bin/python ]]; then
    echo "[run.sh] creating .venv (Python >= 3.10 recommended)"
    "${PYTHON_CREATE:-python3}" -m venv .venv
  fi
  PY=.venv/bin/python
  echo "[run.sh] installing requirements into .venv"
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --quiet -r requirements.txt
fi
"$PY" -c "import numpy, scipy, PIL, pyarrow, pandas, lightgbm, xgboost, sklearn, skimage, jarvis, spglib, pymatgen" \
  || { echo "[run.sh] ERROR: missing dependencies in $PY (pip install -r requirements.txt)"; exit 1; }
"$PY" --version

echo "[run.sh] ensuring data/train.parquet and data/test.parquet"
"$PY" scripts/download_data.py

echo "[run.sh] running the full-structure pipeline from scratch (features -> lattice-a ensemble -> prototype retrieval -> reconstruction -> test)"
export OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
START=$(date +%s)
mkdir -p results submission
"$PY" -u predict_full_structures.py \
  --data-dir data \
  --out-dir submission \
  --n-jobs "${N_JOBS:-8}" 2>&1 | tee results/run.log
END=$(date +%s)
echo "[run.sh] wall-clock time: $((END - START)) s"
echo "[run.sh] outputs: submission/AI-AtomGen-stem*-c2db-test-*.csv.zip (7 files), results/predicted_structures.jsonl, results/run.log"
