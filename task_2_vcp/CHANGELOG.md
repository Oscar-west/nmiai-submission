# Changelog

## 2026-03-22 — Final Round (R23) Feature Engineering & Submission

- **12 new features** added to ML pipeline (54→66 features):
  - Faction conflict (3): `same_faction_r5`, `rival_faction_r5`, `faction_boundary_dist` — uses `owner_id` from observations
  - Food/resource signals (4): `nearest_food_deficit`, `nearest_sett_wealth`, `nearest_sett_defense`, `avg_defense_r5`
  - Port/trade network (3): `port_count_r7`, `dist_to_port`, `max_wealth_r5`
  - Terrain diversity (2): `terrain_entropy_r3`, `forest_cluster_size`
- **XGBoost CV with new features**: avg 85.8 (was 85.1 → **+0.6 out-of-sample**)
- **Softmax NN** built with PyTorch (cross-entropy loss, softmax output). CV avg 85.9 (+0.1 over XGBoost). Not used for final submission due to untested integration.
- **Baselines recomputed** from R4-R22 (95 clean seeds). Removed R1-R3 (no longer in API). Survival baseline 0.312, ruin 0.013.
- **Final model retrained** on R4-R22 with updated baselines and all 66 features.
- **R23 submitted** with XGBoost (alpha=0.8). Calibration: expansion d1=1.64 d2=1.34 cliff at d3, survival=1.44, port=1.04, ruin=0.75.

## 2026-03-22 — Auto-Retrain in Watch Loop

- **Incremental training**: Added `incremental_train()` to `ml_train.py` — uses XGBoost warm-start (`xgb_model` parameter) to add 100 boosting rounds from new data on top of existing model. Much faster than full retrain (~6k samples vs 100k+).
- **Round tracking**: `ml_model.pkl` now stores `trained_rounds` list of round IDs. Enables detecting which completed rounds haven't been trained on yet.
- **Auto-retrain in `watch_round.py`**: `check_and_retrain()` runs on each poll cycle when no active round exists. Detects newly completed rounds with observations, extracts features, and incrementally trains the model.
- R19 appeared during this session — model now trained on all 19 rounds (108,591 samples).

## 2026-03-22 — Full 18-Round Retrain & Alpha Optimization

- **Fetched all 18 rounds**: R1-R2 were missing `round_detail.json`; now all rounds have detail saved. R1-R2 lack observations (never queried), R3-R18 have full observation data.
- **Recomputed baselines** from all 90 seed datasets (18×5). Survival baseline shifted 0.295→0.344, ruin 0.013→0.014.
- **Retrained ML model** on all 18 rounds: 102,976 training samples (up from ~40k). R1-R2 included with uniform heuristic fallback for stacking features.
- **Alpha sweep analysis** via leave-one-round-out CV across alpha=[0.0, 0.1, ..., 1.0]:
  - Old optimal (alpha=0.3 from 6-round CV): avg 84.3
  - New optimal (alpha=0.8): avg 85.1 — with 16 rounds of training data, ML is strong enough to dominate the blend
  - Alpha 0.7-0.8-0.9 essentially tied (85.1); even pure ML (1.0) scores 85.0
  - ML helps most on hard rounds: R11 +5.8, R18 +6.2, R6 +4.3
  - Only R8 slightly prefers heuristic (-0.1 at alpha=0.8)
- **Updated alpha**: `ml_predictor.py` default changed 0.7→0.8
- **In-sample backtest** (alpha=0.8): avg 88.1 across R3-R18. Best: R17=91.4, R15=91.2, R8/R9=91.0. Weakest: R12=79.3, R7=80.2.

## 2026-03-20 — ML Stacking Ensemble (XGBoost)
- **Rewrote `ml_train.py`**: 6 independent XGBoost regressors (one per probability class) with 35 features: 5 terrain one-hots, 5 spatial, 8 per-distance expansion factors, 8 forest expansion factors, 3 round-level factors (survival/port/ruin), 6 heuristic stacking probs.
- **Heuristic stacking**: Heuristic predictor output (6-class probs) used as input features to ML — the key insight that makes ML work with limited training data.
- **Leave-one-round-out CV**: Proper validation using saved observations for calibration replay. CV results at alpha=0.3: R3=85.8 (-1.1), R5=83.2 (+0.5), R6=82.4 (+2.0), R7=71.7 (+1.2). ML helps most on weak rounds.
- **Ensemble blending**: `final = 0.3*ML + 0.7*heuristic`. alpha=0.3 chosen as optimal tradeoff — higher alpha helps R6/R7 but hurts R3/R8.
- **Updated `ml_predictor.py`**: Matches new 35-feature set, generates heuristic predictions as stacking features, configurable alpha blending.
- **Added `--ml` flag to `backtest.py`**: Enables side-by-side ML vs heuristic comparison.
- In-sample backtest: R3=87.6, R4=90.0, R5=84.3, R6=84.0, R7=74.8, R8=90.0 (avg 85.1). Submit via `run_round_ml.py`.

## 2026-03-20 — Data-Driven Baselines & Calibration Improvements
- **Created `compute_baselines.py`**: Fetches ground truth for all completed rounds (R1-R8, 40 seed datasets), computes average GT probability vectors per (terrain_type, coastal/inland, distance) bucket. Outputs `data/baseline_tables.json`.
- **Data-driven baseline tables**: Replaced hardcoded R1-R2 prior tables in `predictor.py` with lookup into precomputed baselines. Also updated calibration constants: `SURVIVAL_BASELINE=0.295` (was 0.44), `RUIN_BASELINE=0.013` (was 0.02), `PORT_RATE_BASELINE` per-distance (was flat 0.14).
- **Forest-specific expansion factors**: Added `forest_expansion_per_dist` calibration — forest cells get their own expansion calibration separate from plains. Forest cells see more close-range colonization than land cells at same distance.
- **Damped ruin/port factors**: Use `sqrt(ruin_factor)` and `sqrt(port_factor)` for forest and land cells. These factors were over-amplified with the new lower baselines (e.g., R6 port_factor 1.92 vs old 1.06).
- **Observation blending k=20**: Reduced from k=30. Grid search across k=[5..100] showed k=20 optimal. Single obs gets 5% weight (was 3%).
- **Enhanced backtest diagnostics**: Added per-terrain-type wKL breakdown to `backtest.py` output.
- Backtest results: R3=86.9 (+6.5), R4=89.4 (+1.0), R5=82.8 (+2.5), R6=80.4 (+0.8), R7=70.5 (+3.7), R8=89.3 (+1.9). Average 83.2 (was 80.5, +2.7).

## 2026-03-20 — Post-mortem R3-R7 & Heuristic Fixes
- **Bug fix**: `port_factor` and `ruin_factor` were counted in `calibrate()` but never assigned — stayed at 1.0. Fixed. This alone brings R3 from 30.7→80.4 in backtest.
- **Per-distance expansion factors**: Added `expansion_per_dist` dict in `predictor.py` — computes separate expansion factor for each distance d=1-8 instead of lumping d=1-3 as "close". Captures steep gradients (R7: d1=1.58, d2=1.07, d3=0.49). Improved R5 by +3.1, R7 by +2.2.
- **Created `backtest.py`**: Replays prediction pipeline against ground truth for completed rounds. Essential for validating changes without waiting for new rounds.
- Backtest results: R3=80.4 (was 30.7), R4=88.4 (was 87.3), R5=80.3 (was 77.2), R6=79.6 (was 80.4), R7=66.8 (was 64.6).
- R8 already submitted before fixes — improvements apply from R9 onwards via `watch_round.py`.
