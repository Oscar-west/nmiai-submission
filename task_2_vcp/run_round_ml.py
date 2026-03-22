"""
ML-based round orchestrator. Same as run_round.py but uses MLPredictor.
Falls back to heuristic if no ml_model.pkl exists.

Usage:
  export ASTAR_TOKEN="your_jwt_token"
  python run_round_ml.py              # auto-detect active round
  python run_round_ml.py <round_id>   # specify round explicitly
"""
import sys
import json
import os
import time
import numpy as np
from api_client import AstarClient
from map_analysis import analyze_initial_state
from query_strategy import plan_queries
from ml_predictor import MLPredictor
from submission import submit_all_seeds, validate_prediction


def main(round_id=None):
    client = AstarClient()

    # ── 1. Find the round
    if round_id:
        print(f"Using specified round: {round_id}")
    else:
        active = client.get_active_round()
        if active:
            round_id = active["id"]
            print(f"Active round {active['round_number']}: {round_id}")
        else:
            print("No active round found.")
            for r in client.get_rounds()[-3:]:
                print(f"  Round {r['round_number']} ({r['status']}): {r['id']}")
            return

    # ── 2. Get round details
    print("\nFetching round details...")
    detail = client.get_round_detail(round_id)
    width = detail["map_width"]
    height = detail["map_height"]
    seeds_count = detail["seeds_count"]
    print(f"Map: {width}x{height}, {seeds_count} seeds")

    client.save_round_data(round_id, detail, "round_detail.json")

    # ── 3. Analyze initial grids
    print("\nAnalyzing initial states...")
    analyses = []
    for i, state in enumerate(detail["initial_states"]):
        analysis = analyze_initial_state(state)
        n_sett = len([s for s in state["settlements"] if s.get("alive", True)])
        n_ports = len([s for s in state["settlements"] if s.get("has_port", False)])
        print(f"  Seed {i}: {n_sett} settlements ({n_ports} ports)")
        analyses.append(analysis)

    # ── 4. Check budget
    try:
        budget = client.get_budget()
        queries_used = budget.get("queries_used", 0)
        queries_max = budget.get("queries_max", 50)
        print(f"\nBudget: {queries_used}/{queries_max} queries used")
        remaining = queries_max - queries_used
        all_queries = plan_queries(analyses, width, height)
        queries_to_run = all_queries[:remaining] if remaining > 0 else []
        print(f"Planned {len(all_queries)} queries, will run {len(queries_to_run)}")
    except Exception as e:
        print(f"Could not check budget: {e}")
        queries_to_run = plan_queries(analyses, width, height)

    # ── 5. Execute queries (or load from disk if budget exhausted)
    predictor = MLPredictor()
    if queries_to_run:
        print(f"\nRunning {len(queries_to_run)} simulation queries...")
        all_results = []
        for i, (seed_idx, vx, vy, vw, vh) in enumerate(queries_to_run):
            try:
                result = client.simulate(round_id, seed_idx, vx, vy, vw, vh)
                predictor.add_observation(seed_idx, vx, vy, result["grid"], result.get("settlements", []))
                all_results.append({
                    "seed_index": seed_idx,
                    "viewport": {"x": vx, "y": vy, "w": vw, "h": vh},
                    "grid": result["grid"],
                    "settlements": result["settlements"],
                })
            except Exception as e:
                print(f"  Query {i} failed: {e}")
                break

        client.save_round_data(round_id, all_results, "observations.json")
        print(f"Completed {len(all_results)} queries")
    else:
        # Try loading saved observations from disk
        obs_path = os.path.join("data", "rounds", round_id, "observations.json")
        if os.path.exists(obs_path):
            print(f"\nLoading saved observations from {obs_path}...")
            with open(obs_path) as f:
                saved_obs = json.load(f)
            for obs in saved_obs:
                predictor.add_observation(
                    obs["seed_index"], obs["viewport"]["x"], obs["viewport"]["y"],
                    obs["grid"], obs.get("settlements", [])
                )
            print(f"  Loaded {len(saved_obs)} observations from disk")
        else:
            print("\n  WARNING: No queries and no saved observations! Predictions will use priors only.")

    # ── 6. Calibrate
    print("\nCalibrating from observations...")
    predictor.calibrate(analyses)

    # ── 7. Build predictions
    print("\nBuilding ML predictions...")
    predictions = {}
    for seed_idx in range(seeds_count):
        pred = predictor.build_prediction(seed_idx, analyses[seed_idx])
        predictions[seed_idx] = pred
        valid, msg = validate_prediction(pred, height, width)
        print(f"  Seed {seed_idx}: valid={valid} ({msg})")

    # ── 8. Submit
    print("\nSubmitting predictions...")
    results = submit_all_seeds(client, round_id, predictions, seeds_count)
    print("\nDone!")
    for r in results:
        print(f"  {r}")


if __name__ == "__main__":
    rid = sys.argv[1] if len(sys.argv) > 1 else None
    main(rid)
