# MicroscopyGPT C2DB STEM — full 2D crystal structure reconstruction

Reproducible, CPU-only solver that reconstructs the **complete 2D crystal structure** of a
C2DB material from its simulated STEM image and chemical formula: all six lattice parameters
(*a*, *b*, *c*, *α*, *β*, *γ*), the atomic species and the 3D fractional coordinates, written
as a POSCAR.

It covers all seven **JARVIS-Leaderboard / CharacterizationBench** `c2db_stem` benchmarks:

| Benchmark | Target | Metric |
|---|---|---|
| `AI-AtomGen-stem-c2db-test-rmse` | full structure (POSCAR) | StructureMatcher RMSD (`ltol=0.3, stol=0.5, angle_tol=10°`) |
| `AI-AtomGen-stem_a-c2db-test-mae` | lattice *a* (Å) | MAE |
| `AI-AtomGen-stem_b-c2db-test-mae` | lattice *b* (Å) | MAE |
| `AI-AtomGen-stem_c-c2db-test-mae` | lattice *c* (Å) | MAE |
| `AI-AtomGen-stem_alpha-c2db-test-mae` | *α* (°) | MAE |
| `AI-AtomGen-stem_beta-c2db-test-mae` | *β* (°) | MAE |
| `AI-AtomGen-stem_gamma-c2db-test-mae` | *γ* (°) | MAE |

## Results

All scalar lattice parameters are read back from the reconstructed POSCARs. Lower is better
for MAE/RMSD; higher is better for match rates.

| Metric | `qwen3vl8b_wide_lora` (#1 on the leaderboard) | `brezelstem` (PR #53) | Ours: 5-fold CV on train (N = 3,155) | **Ours: held-out test (N = 352)** |
|---|---|---|---|---|
| Valid POSCAR | 100.00 % | 100.00 % | 100.00 % | **100.00 %** (352/352) |
| Exact composition | 99.43 % | 91.76 % | 100.00 % | **99.72 %** (351/352) |
| *a* MAE (Å) | 0.1784 | 0.1588 | 0.00934 (valid images) / 0.01084 (all) | **0.00577** |
| *b* MAE (Å) | 0.2017 | 0.1644 | 0.05981 | **0.06207** |
| *c* MAE (Å) | 0.3030 | 0.4697 | 0.18574 | **0.19526** |
| *α* MAE (°) | 0.000 | 0.000 | 0.000 | **0.000** |
| *β* MAE (°) | 0.000 | 0.000 | 0.000 | **0.000** |
| *γ* MAE (°) | 1.455 | 1.045 | 0.656 | **0.730** |
| Official StructureMatcher RMSD (0.3/0.5/10°) | 0.0593 | 0.0948 | 0.0417 (median 0.0156) | **0.0384** (median 0.0145) |
| Official match (0.3/0.5/10°) | 93.75 % | 85.23 % | 98.3 % | **97.44 %** (343/352) |
| Standard match (0.2/0.3/5°) | 80.68 % | 66.19 % | 91.8 % | **89.77 %** (316/352) |
| Tight match (0.05/0.1/2°) | 67.05 % | 46.02 % | 82.1 % | **83.81 %** (295/352) |
| Runtime | GPU training (1× A100, ~44 min reported) | GPU (RTX 4090) | — | **~9.4 min end-to-end from scratch on 8 CPU cores, no GPU** |

The competitor columns were recomputed from the submission files of `qwen3vl8b_wide_lora` and
`brezelstem` in [`atomgptlab/jarvis_leaderboard`](https://github.com/atomgptlab/jarvis_leaderboard)
(`develop` branch), using the official StructureMatcher settings. The official RMSD is the mean
over matched structures, as in the leaderboard code. The held-out test column is reproduced
end-to-end by `./run.sh`.

## Method

The pipeline is physics-guided: it retrieves and adapts training structures and checks them by
forward-simulating STEM images. It uses no pretrained neural network and no GPU.

1. **Lattice *a*.** The frozen Phase 5 (`v10 + v11`) lattice-*a* solver is retrained on the
   3,155-sample train split: FFT/ZNCC sub-pixel lattice extraction, physics retrieval features,
   a bagged XGBoost/LightGBM ensemble, `fast_stem` forward-STEM verification and multi-harmonic
   5×5 weighted-least-squares refinement (`submission/predict_submission.py`, `src/features_v4.py`,
   `src/fast_stem.py`).
2. **Prototype retrieval.** Each query is matched to training structures with the same
   stoichiometry (falling back to the same number of species). Candidates are pre-ranked by
   chemistry (group signature, element-group overlap), lattice type and agreement with the
   predicted *a*. The top prototypes are then scored by rendering their (001) surface projection
   at the query scale and correlating it with the query image (D4-invariant ZNCC at 128×128 for
   coarse screening, 256×256 for fine scoring), allowing element substitutions within the query
   composition and several *b* / *γ* hypotheses guided by the image's ZNCC geometry
   (`src/full_struct_cv.py`, `src/full_struct_cv_v2.py`).
3. **In-plane cell.** *b* comes from the best prototype/hypothesis, optionally refined by the
   multi-harmonic WLS fit for rectangular/oblique cells; *γ* is fixed by the lattice class
   (60°/120° hexagonal, 90° square/rectangular, prototype value otherwise); *α* = *β* = 90°.
4. **Out-of-plane structure.** The prototype's fractional *x*, *y* coordinates and absolute
   *z* offsets are transferred (with an *x*/*y* swap when selected). Two 2-seed LightGBM (L1)
   models predict residuals for *c* and the slab *z* span from prototype, consensus and chemistry
   features. They are trained on **strictly leave-one-out** reconstructions of the training set.
   The *z* coordinates are rescaled by a blend of geometric and predicted slab-span scalings.
5. **Outputs.** Each structure is written as a POSCAR. The six scalar submissions are then
   computed **only from those POSCARs** (`Poscar.from_string(...).lattice`), so the scalar and
   structure benchmarks are mutually consistent.

## Zero-leakage guarantee

- All training (lattice-*a* ensemble, retrieval libraries, leave-one-out prototype features,
  *c* / *z*-span models) uses **only `train.parquet` (3,155 samples)**.
- Test inference uses only each test image, its question text (formula) and the training data.
- Test targets are read **only after** all predictions are final, to compute the reported
  metrics and to fill the `target` column required by the leaderboard CSV format.

## Reproduce

Requirements: Linux/macOS, Python ≥ 3.10 (developed on Python 3.12), ~8 GB RAM, internet access
to download the data (~125 MB) and dependencies on the first run.

```bash
git clone https://github.com/faridf/microscopygpt-stem-full-structure.git
cd microscopygpt-stem-full-structure
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHON_BIN=.venv/bin/python ./run.sh
```

or simply `./run.sh`, which creates `.venv` and installs `requirements.txt` itself.

`run.sh` (`set -euo pipefail`):
1. creates `.venv` and installs `requirements.txt` (or uses `PYTHON_BIN=/path/to/python ./run.sh`);
2. runs `scripts/download_data.py`, which downloads `train.parquet` and `test.parquet` from the
   Hugging Face dataset [`knc6/microscopygpt-c2db-stem`](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem)
   into `data/` (skipped if present; SHA-256 verified);
3. sets `OMP_WAIT_POLICY=PASSIVE` and runs `predict_full_structures.py` **from scratch** on 8
   workers (`N_JOBS` to change);
4. writes the 7 `submission/*.csv.zip` files, `results/predicted_structures.jsonl` (one
   reconstructed structure per test ID, with POSCAR and atomgpt-format answer) and
   `results/run.log`, and prints the full evaluation.

Expected output (evaluation block):

```
HELD-OUT TEST RESULTS (N=352, strictly from reconstructed POSCARs)
  Valid POSCAR rate     : 352/352 (100.00%)
  Exact formula rate    : 351/352 (99.72%)
  a MAE                 : 0.00577 A
  b MAE                 : 0.06207 A
  c MAE                 : 0.19526 A
  alpha MAE             : 0.00000 deg
  beta MAE              : 0.00000 deg
  gamma MAE             : 0.73011 deg
  LB RMSD (0.3/0.5/10)  : 0.03836  (median 0.01452)
  LB Match (0.3/0.5/10) : 343/352 (97.44%)
  Std Match (0.2/0.3/5) : 316/352 (89.77%)
  Tight Match(.05/.1/2) : 295/352 (83.81%)
```

Note: `spglib` is pinned in `requirements.txt` because `jarvis-tools` uses it for the
conventional-cell construction in `fast_stem`; without it the verification step can pick a
different candidate. Gradient-boosting results can differ slightly across platforms, library
builds or thread counts; the committed predictions were produced with the pinned versions in
`requirements.txt`.

## Repository layout

```
.
├── run.sh                          # one-command end-to-end reproduction
├── requirements.txt                # pinned dependencies
├── predict_full_structures.py      # full-structure pipeline, CSV writer and evaluation
├── scripts/
│   └── download_data.py            # downloads + verifies train/test parquet from Hugging Face
├── src/
│   ├── features_v4.py              # ZNCC/FFT sub-pixel lattice extraction, candidates, folded patches
│   ├── fast_stem.py                # forward STEM simulation for candidate verification
│   ├── full_struct_cv.py           # prototype parsing, element mappings, D4 FFT matching, StructureMatcher eval
│   └── full_struct_cv_v2.py        # ZNCC geometry analysis used by prototype retrieval
├── submission/                     # JARVIS-Leaderboard contribution files
│   ├── predict_submission.py       # Phase 5 (v10+v11) lattice-a pipeline (imported by the full-structure solver)
│   ├── AI-AtomGen-stem-c2db-test-rmse.csv.zip
│   ├── AI-AtomGen-stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip
│   ├── metadata.json
│   └── run.sh
├── data/                           # downloaded (git-ignored)
└── results/                        # run log and predicted structures (git-ignored)
```

## JARVIS-Leaderboard submission

`submission/` follows the layout of a `jarvis_leaderboard/contributions/<team>/` folder:

- 7 `.csv.zip` files, each containing a single CSV with the same base name, columns
  `id,target,prediction` and all 352 test IDs (POSCAR strings with literal `\n` line breaks for
  the structure benchmark);
- `metadata.json`: model name, team, software/hardware, project URL, etc.;
- `run.sh`: regenerates the submission by running the top-level `./run.sh`.

To submit, copy the contents of `submission/` (except `predict_submission.py`) into
`jarvis_leaderboard/contributions/<your_team_name>/` in a fork of
[atomgptlab/jarvis_leaderboard](https://github.com/atomgptlab/jarvis_leaderboard) and open a pull
request. Fill in `author_email` in `metadata.json` first; the leaderboard check requires an
address containing `@`.

## Data

Dataset: [`knc6/microscopygpt-c2db-stem`](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem)
(train 3,155 / test 352 simulated STEM images of C2DB 2D materials). The data is not
redistributed in this repository.
