# AINM Competition Submission

Repository for the [AINM competition](https://app.ainm.no) containing solutions for all three tasks.

## Repository Structure

| Directory | Task Name | Description |
|-----------|-----------|-------------|
| `task_1_aaa/` | **Autonomous Accounting Agent** (Tripletex) | AI agent that autonomously executes accounting tasks via the Tripletex API |
| `task_2_vcp/` | **Viking Civilization Prediction** (Astar Island) | Predicting terrain outcomes of a Norse civilization simulator |
| `task_3_od/` | **Object Detection** (NorgesGruppen Data) | Grocery product detection and classification on store shelf images |

---

## Task 1 — Autonomous Accounting Agent (`task_1_aaa/`)

A FastAPI-based AI agent that receives natural-language accounting task prompts (in 7 languages) and autonomously executes them against the Tripletex accounting API. Uses an LLM-driven plan-then-execute architecture:

1. **Plan generation** via LLM (Gemini primary, Claude fallback) — produces a JSON plan of API steps.
2. **Deterministic execution** — resolves variables, calls Tripletex API endpoints, handles errors and auto-recovery.

**Server entry point:** `task_1_aaa/app/main.py`
**Deployed on:** GCP Cloud Run

### Key files

- `app/main.py` — FastAPI server with `/solve` endpoint
- `app/planner.py` — Core plan generation and execution logic
- `app/system_prompt.py` — API schemas and task patterns for all 30 task types
- `app/tripletex_client.py` — Authenticated HTTP client for Tripletex API
- `app/config.py` — Environment-based configuration
- `app/file_handler.py` — PDF/image/CSV extraction for task attachments
- `Dockerfile` — Cloud Run deployment configuration
- `requirements.txt` — Python dependencies

---

## Task 2 — Viking Civilization Prediction (`task_2_vcp/`)

Predict the final terrain state of a procedurally-generated 40x40 Norse civilization simulation using limited observations. Uses a hybrid heuristic + ML ensemble approach:

1. **Query planning** — 50 strategic viewport queries across 5 random seeds covering the map.
2. **Heuristic calibration** — Learns hidden round parameters (expansion, survival, port, ruin factors) from observations.
3. **ML ensemble** — 6 independent XGBoost regressors (one per terrain class) trained on 66 features, blended with heuristic predictions (80/20 ML/heuristic).

**Output:** 40x40x6 probability tensor per seed predicting 6 terrain classes (Empty, Settlement, Port, Ruin, Forest, Mountain).

### Key files

- `run_round.py` — Main orchestrator (heuristic-only mode)
- `run_round_ml.py` — Main orchestrator (ML ensemble mode)
- `predictor.py` — Heuristic predictor with calibration
- `ml_predictor.py` — ML + heuristic ensemble predictor
- `ml_train.py` — XGBoost model training with cross-validation
- `query_strategy.py` — Optimal viewport query planning
- `api_client.py` — Astar Island API client
- `backtest.py` — Validation against ground truth
- `requirements.txt` — Python dependencies

---

## Task 3 — Object Detection (`task_3_od/`)

Detect and classify grocery products on Norwegian store shelves using a two-stage pipeline:

1. **Stage 1 — Detection (70% of score):** A YOLOv8s model (single-class, 1280x1280 input) localizes all products on the shelf.
2. **Stage 2 — Classification (30% of score):** An EfficientNet-B3 classifier identifies each cropped product's category (356 classes).

**Inference entry point:** `task_3_od/submission/run.py`
**Training scripts:** `task_3_od/scripts/`

### Key files

- `submission/run.py` — Inference script (input: image directory, output: predictions JSON)
- `submission/detector.onnx` — YOLOv8s object detector (ONNX)
- `submission/classifier.onnx` — EfficientNet-B3 product classifier (ONNX)
- `scripts/train.py` — YOLOv8 detector training
- `scripts/train_classifier.py` — EfficientNet-B3 classifier training
- `scripts/evaluate.py` — Compute competition score (detection mAP + classification mAP)
