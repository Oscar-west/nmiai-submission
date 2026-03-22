"""
Backtest: replay predictions against ground truth for completed rounds.

Loads saved observations, replays calibration + prediction with current predictor code,
fetches ground truth via API, and computes KL divergence score locally.

Usage:
  export ASTAR_TOKEN="your_jwt_token"
  python backtest.py                    # backtest all completed rounds we have data for
  python backtest.py --round 7          # backtest specific round number
"""
import argparse
import gc
import json
import os
import numpy as np
from api_client import AstarClient
from map_analysis import analyze_initial_state
from predictor import Predictor
from config import NUM_CLASSES


ROUND_DATA_DIR = "data/rounds"


def compute_score(prediction, ground_truth):
    """Compute entropy-weighted KL divergence score (same as server scoring)."""
    gt = np.clip(ground_truth, 1e-10, 1.0)
    pred = np.clip(prediction, 1e-10, 1.0)

    entropy = -np.sum(gt * np.log(gt), axis=-1)
    kl = np.sum(gt * np.log(gt / pred), axis=-1)

    dynamic_mask = entropy > 0.1
    n_dynamic = dynamic_mask.sum()

    if n_dynamic == 0:
        return 100.0, 0, 0.0

    weighted_kl = np.sum(entropy[dynamic_mask] * kl[dynamic_mask]) / np.sum(entropy[dynamic_mask])
    score = max(0, min(100, 100 * np.exp(-3 * weighted_kl)))

    return score, n_dynamic, weighted_kl


def _create_predictor(use_ml=False, use_nn=False):
    """Create appropriate predictor based on mode."""
    if use_nn:
        from nn_predictor import NNPredictor
        return NNPredictor()
    if use_ml:
        from ml_predictor import MLPredictor
        return MLPredictor()
    return Predictor()


def backtest_round(client, round_id, round_number, use_ml=False, use_nn=False):
    """Replay prediction pipeline for one round and compare against ground truth."""
    print(f"\n{'='*60}")
    print(f"Backtesting Round {round_number} ({round_id[:8]})")
    print(f"{'='*60}")

    # Load saved round detail
    detail_path = os.path.join(ROUND_DATA_DIR, round_id, "round_detail.json")
    obs_path = os.path.join(ROUND_DATA_DIR, round_id, "observations.json")

    if not os.path.exists(detail_path):
        print(f"  No saved round detail, fetching from API...")
        detail = client.get_round_detail(round_id)
    else:
        with open(detail_path) as f:
            detail = json.load(f)

    if not os.path.exists(obs_path):
        print(f"  No saved observations, skipping (can't replay without observations)")
        return None

    with open(obs_path) as f:
        observations = json.load(f)

    seeds_count = detail["seeds_count"]
    H, W = detail["map_height"], detail["map_width"]

    # Analyze initial states
    analyses = [analyze_initial_state(state) for state in detail["initial_states"]]

    # Replay: feed observations into predictor
    predictor = _create_predictor(use_ml, use_nn)
    for obs in observations:
        seed_idx = obs["seed_index"]
        vp = obs["viewport"]
        predictor.add_observation(seed_idx, vp["x"], vp["y"], obs["grid"], obs.get("settlements", []))

    # Calibrate
    print("  Calibration:")
    predictor.calibrate(analyses)

    # Build predictions and score against ground truth
    scores = []
    for seed_idx in range(seeds_count):
        try:
            data = client.get_analysis(round_id, seed_idx)
        except Exception as e:
            print(f"  Seed {seed_idx}: could not fetch ground truth ({e})")
            scores.append(None)
            continue

        gt = np.array(data["ground_truth"])
        pred = predictor.build_prediction(seed_idx, analyses[seed_idx])

        score, n_dynamic, weighted_kl = compute_score(pred, gt)
        actual_score = data.get("score")
        scores.append(score)
        print(f"  Seed {seed_idx}: backtest={score:.1f}  actual={actual_score}  (dynamic={n_dynamic}, wKL={weighted_kl:.4f})")

        # Per-terrain KL breakdown
        initial_grid = analyses[seed_idx]["grid"]
        gt_clipped = np.clip(gt, 1e-10, 1.0)
        pred_clipped = np.clip(pred, 1e-10, 1.0)
        entropy = -np.sum(gt * np.log(gt_clipped), axis=-1)
        kl = np.sum(gt * np.log(gt_clipped / pred_clipped), axis=-1)
        dynamic_mask = entropy > 0.1
        terrain_labels = {0: "Empty", 1: "Settl", 2: "Port", 3: "Ruin", 4: "Forest", 11: "Plains"}
        for tc in [1, 2, 4, 11, 0]:
            mask = (initial_grid == tc) & dynamic_mask
            n = mask.sum()
            if n > 0:
                t_wkl = np.sum(entropy[mask] * kl[mask]) / np.sum(entropy[mask])
                name = terrain_labels.get(tc, f"t{tc}")
                print(f"    {name:8s}: {n:4d} cells, wKL={t_wkl:.4f}")

    valid_scores = [s for s in scores if s is not None]
    if valid_scores:
        avg = sum(valid_scores) / len(valid_scores)
        print(f"\n  Round {round_number} backtest average: {avg:.1f}")
        return avg
    return None


def main(round_number=None, use_ml=False, use_nn=False):
    client = AstarClient()
    rounds = client.get_rounds()
    completed = [r for r in rounds if r["status"] == "completed"]
    completed.sort(key=lambda r: r["round_number"])

    if round_number:
        completed = [r for r in completed if r["round_number"] == round_number]
        if not completed:
            print(f"Round {round_number} not found or not completed.")
            return

    mode = "NN softmax" if use_nn else ("ML ensemble" if use_ml else "heuristic")
    print(f"Backtesting {len(completed)} rounds with {mode} predictor\n")

    results = {}
    for r in completed:
        rn = r["round_number"]
        avg = backtest_round(client, r["id"], rn, use_ml=use_ml, use_nn=use_nn)
        if avg is not None:
            results[rn] = avg
        gc.collect()

    # Summary
    if results:
        print(f"\n{'='*60}")
        print("BACKTEST SUMMARY")
        print(f"{'='*60}")
        for rn in sorted(results):
            print(f"  Round {rn}: {results[rn]:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=None, help="Specific round number to backtest")
    parser.add_argument("--ml", action="store_true", help="Use ML ensemble predictor instead of heuristic")
    parser.add_argument("--nn", action="store_true", help="Use NN softmax predictor")
    args = parser.parse_args()
    main(args.round, use_ml=args.ml, use_nn=args.nn)
