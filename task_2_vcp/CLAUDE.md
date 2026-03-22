# Astar Island — Viking Civilisation Prediction

ML challenge: observe a black-box Norse civilisation simulator through limited viewports, predict the H×W×6 probability distribution of terrain types across the full map. Scored by entropy-weighted KL divergence.

# Rules

- Don't assume — ask the user to confirm assumptions with knowledge
- Always backtest before submitting predictor changes
- Update CHANGELOG.md at end of each session with a summary of changes

# Key Commands

```
python run_round.py              # Heuristic pipeline (auto-detect active round)
python run_round_ml.py           # ML ensemble pipeline
python backtest.py [--ml]        # Validate against ground truth
python ml_train.py [--cv]        # Train / cross-validate XGBoost
python compute_baselines.py      # Recompute baseline tables from GT
python watch_round.py [--ml]     # Auto-submit on new rounds
python analyze_past.py           # Post-round GT comparison
```

# Environment

- Auth: `ASTAR_TOKEN` env var (JWT from app.ainm.no cookies)
- API base: `https://api.ainm.no/astar-island`
- Rate limits: 5 req/sec simulate, 2 req/sec submit
- Budget: 50 queries/round shared across 5 seeds, 40x40 map
- Deps: requests, numpy, xgboost

# Domain Essentials

- 6 prediction classes: 0=Empty, 1=Settlement, 2=Port, 3=Ruin, 4=Forest, 5=Mountain
- Internal terrain codes 10=Ocean, 11=Plains both map to class 0
- Mountains are static. Forests mostly static but can reclaim ruins.
- Score = `100 * exp(-3 * entropy_weighted_KL)` — range 0-100, higher = better
- NEVER assign probability 0.0 to any class — floor at 0.01, renormalize to sum 1.0
- Predictions: H×W×6 tensor, `prediction[y][x][class]`, each cell sums to 1.0

# Pipeline

1. `query_strategy.py` plans 50 viewports (9 full-coverage grids × 5 seeds + 5 bonus)
2. `api_client.py` executes simulate queries, stores observations
3. `predictor.py` calibrates expansion/survival/port/ruin factors from observations
4. `predictor.build_prediction()` blends priors + observations per cell per seed
5. `submission.py` validates and submits all 5 seeds

ML variant adds: heuristic output as stacking features → 6 XGBoost regressors → `0.8*ML + 0.2*heuristic` blend

# Data Layout

```
data/rounds/{uuid}/round_detail.json    # Initial states, map dimensions
data/rounds/{uuid}/observations.json    # All viewport query results
data/baseline_tables.json               # Avg GT probs per (terrain, coast, dist) bucket
ml_model.pkl                            # Trained XGBoost ensemble (6 models)
```

# Current Model State

- Ensemble: alpha=0.8 (80% ML, 20% heuristic), blend_k=20
- Calibration baselines: survival=0.344, ruin=0.014, port per-distance
- CV avg (R3-R18, leave-one-out): heuristic=83.0, ML ensemble(a=0.8)=85.1
- Trained on 18 rounds (R1-R18), 102k samples
- Weak rounds: R12 (67.2 heuristic / 69.8 ML), R7 (70.8 / 73.8)

# Reference (read on demand, not auto-loaded)

- Full API docs + simulation mechanics: CONTEXT.md
- Challenge overview: https://app.ainm.no/docs/astar-island/overview
- Submission page: https://app.ainm.no/submit/astar-island
- Session history: CHANGELOG.md
