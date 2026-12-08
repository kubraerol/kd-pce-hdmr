# Knowledge distillation into analytically decomposable students (PCE–HDMR)

Code for the MSc candidate assignment *"Knowledge Distillation into Analytically
Decomposable Students: Explainable AI via Polynomial Chaos Expansion and HDMR"*
(TÜBİTAK 1001, ITU).

A frozen black-box **teacher** (XGBoost) is distilled into two transparent
**students**, and their explanations are compared with each other and with a
post-hoc explainer of the teacher:

| | Student 1: sparse PCE–HDMR | Student 2: EBM / GA²M |
|---|---|---|
| Form | $f_0+\sum_j f_j(x_j)+\sum_{i<j} f_{ij}(x_i,x_j)+\dots$, each $f$ a sum of orthonormal Legendre products | $b+\sum_j h_j(x_j)+\sum_{(i,j)\in P} h_{ij}(x_i,x_j)$, each $h$ a lookup table |
| Fitting | LAR ranking + OLS re-fit, size chosen by LOO error (Blatman & Sudret, 2011) | cyclic gradient boosting (Lou et al., 2012/2013), distilled as in Tan et al. (2018) |
| Explanation | Sobol' indices **analytically** from the coefficients (Sudret, 2008) | variance share of each shape function |

Every student is distilled in two variants:

* **`data`** – distillation set = training inputs, labelled with the teacher's logit;
* **`aug`** – training inputs **plus** an equal number of synthetic points whose
  features are resampled independently from their empirical marginals, also
  labelled by the teacher (the teacher is a free oracle; cf. Buciluǎ et al., 2006).

Reference explanations of the teacher: Monte-Carlo Sobol' indices (Saltelli/Jansen
pick-freeze estimators, independent inputs) and TreeSHAP (mean |SHAP|).

## Datasets

| Name | Source | n | d | Task |
|---|---|---|---|---|
| MAGIC Gamma Telescope | [OpenML 1120](https://www.openml.org/d/1120) / [UCI 159](https://doi.org/10.24432/C52C8B) | 19,020 | 10 | gamma vs hadron |
| UCI HAR (smartphones) | [UCI 240](https://doi.org/10.24432/C54S4K) | 3,683 | 561 | STANDING vs SITTING |

Both are downloaded automatically on first run and cached in `data/`.
MAGIC uses a stratified 60/20/20 train/val/test split. HAR is split **by
subject**: UCI's official 9 test subjects form the test set, and the 21
training subjects are split by subject into train/validation, so no person
appears in both training and test data.

*Musk v2* (UCI 75) was tried first as the high-dimensional dataset; with a
molecule-grouped split the teacher is at chance level (test AUC ≈ 0.51), so it
was replaced by HAR. It can still be run with `--datasets musk`.

## Reproducing the results

Requirements: Python 3.10+ (tested with 3.12.16 on macOS arm64). No GPU needed;
the full run takes about 10–15 minutes on a laptop CPU.

```bash
git clone https://github.com/kubraerol/kd-pce-hdmr.git && cd kd-pce-hdmr

# option A: uv (https://docs.astral.sh/uv/)
uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements.txt
# option B: plain venv
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1) unit tests: PCE recovers known Sobol' indices (toy example, x1*x2, Ishigami)
.venv/bin/python -m pytest tests -q

# 2) all experiments (teacher, both students, both variants, explanations)
.venv/bin/python scripts/run_experiments.py            # --quick for a 1-minute smoke test

# 3) figures (report/figures/*.pdf) and LaTeX tables (report/tables/*.tex)
.venv/bin/python scripts/make_figures.py
```

All randomness is seeded (`--seed`, default 0).

**macOS note.** XGBoost needs the OpenMP runtime `libomp`. If it is not
installed (`brew install libomp`), `kdpce/_compat.py` transparently re-launches
the script with the copy of `libomp` that ships with scikit-learn.

## Repository layout

```
kdpce/
  pce.py          sparse PCE–HDMR student, analytic Sobol' indices, main effects
  ebm.py          EBM (GA2M) student and its variance-based importance
  teacher.py      XGBoost teacher (train, save, reload frozen), TreeSHAP
  evaluation.py   fidelity metrics, Monte-Carlo Sobol', explanation agreement
  data.py         dataset download and splits
scripts/
  run_experiments.py   -> results/<dataset>/results.json
  make_figures.py      -> report/figures/*.pdf, report/tables/*.tex
tests/test_pce.py      sanity checks against known Sobol' indices
```

## Metrics

* **Fidelity** (student vs teacher): decision *agreement* (same predicted class)
  and $R^2$ on the teacher's logit, on the real test set and on *mixed points*
  (test points whose features are resampled independently).
* **Simplicity**: number of terms.
* **Explanation agreement**: how many of the top-k features two explanations
  share (k = 3 for MAGIC, k = 10 for HAR). Explanations compared: PCE total
  Sobol' indices, EBM variance shares, the teacher's Monte-Carlo Sobol' indices
  and the teacher's mean |SHAP|.

## Main results (seed 0)

| Data | Student | #terms | Agreement (test) | Agreement (mixed points) | Shared top-k with teacher Sobol' |
|---|---|---|---|---|---|
| MAGIC | PCE-data | 245 | 0.953 | 0.730 | 1/3 |
| MAGIC | PCE-aug  | 400 | 0.959 | 0.935 | 3/3 |
| MAGIC | EBM-data | 20  | 0.958 | 0.765 | 3/3 |
| MAGIC | EBM-aug  | 20  | 0.954 | 0.902 | 3/3 |
| HAR   | PCE-data | 266 | 0.939 | 0.489 | 2/10 |
| HAR   | PCE-aug  | 370 | 0.939 | 0.854 | 8/10 |
| HAR   | EBM-data | 571 | 0.925 | 0.716 | 6/10 |
| HAR   | EBM-aug  | 571 | 0.930 | 0.834 | 8/10 |

All students copy the teacher well on the test data. With strongly correlated
features (MAGIC `fConc`/`fConc1`, HAR's duplicated features), the students
trained on data alone agree less with the teacher on mixed points, and the
PCE-data student ranks the features differently from the teacher. In these two
experiments (one random seed), adding teacher-labelled mixed points to the
training set ("aug") made the explanations agree much better. See
`report/main.tex` for details and limitations.
