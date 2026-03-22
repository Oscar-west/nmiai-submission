"""
Auto-watcher: polls for new active rounds and runs the pipeline automatically.
Also incrementally retrains the ML model when new ground truth becomes available.

Usage:
  python watch_round.py              # polls every 2 minutes
  python watch_round.py --interval 60  # polls every 60 seconds

Leave this running in a terminal overnight. When a new round starts,
it will automatically query, predict, and submit. Between rounds, it
checks for newly completed rounds and incrementally trains the ML model.
"""
import argparse
import gc
import time
import json
import os
import numpy as np
from datetime import datetime
from api_client import AstarClient
from run_round import main as run_round_heuristic
from run_round_ml import main as run_round_ml

SUBMITTED_ROUNDS_FILE = "data/submitted_rounds.json"
ROUND_DATA_DIR = "data/rounds"


def load_submitted_rounds():
    if os.path.exists(SUBMITTED_ROUNDS_FILE):
        with open(SUBMITTED_ROUNDS_FILE) as f:
            return set(json.load(f))
    return set()


def save_submitted_round(round_id):
    submitted = load_submitted_rounds()
    submitted.add(round_id)
    os.makedirs(os.path.dirname(SUBMITTED_ROUNDS_FILE), exist_ok=True)
    with open(SUBMITTED_ROUNDS_FILE, "w") as f:
        json.dump(list(submitted), f)


def check_and_retrain(client):
    """Check for completed rounds not yet trained on, and incrementally train."""
    from ml_train import load_model_metadata, train_on_single_round, incremental_train

    model_data = load_model_metadata()
    if model_data is None:
        print(f"[{_now()}] No ML model found, skipping retrain check")
        return

    trained_rounds = set(model_data.get("trained_rounds", []))
    rounds = client.get_rounds()
    completed = [r for r in rounds if r["status"] == "completed"]

    # Find completed rounds not yet trained on that have observations
    untrained = []
    for r in completed:
        rid = r["id"]
        if rid in trained_rounds:
            continue
        obs_path = os.path.join(ROUND_DATA_DIR, rid, "observations.json")
        if not os.path.exists(obs_path):
            continue
        untrained.append(r)

    if not untrained:
        return

    print(f"\n[{_now()}] Found {len(untrained)} new round(s) to train on:")
    for r in untrained:
        print(f"  R{r['round_number']} ({r['id'][:8]})")

    # Collect data from all untrained rounds
    all_X, all_Y, all_W = [], [], []
    new_round_ids = []

    for r in untrained:
        result = train_on_single_round(client, r)
        if result is None:
            continue
        X, Y, W, rid = result
        all_X.append(X)
        all_Y.append(Y)
        all_W.append(W)
        new_round_ids.append(rid)

    if not all_X:
        print(f"[{_now()}] No usable data from new rounds")
        return

    X_new = np.concatenate(all_X)
    Y_new = np.concatenate(all_Y)
    W_new = np.concatenate(all_W)
    del all_X, all_Y, all_W
    gc.collect()

    print(f"[{_now()}] Incrementally training on {len(X_new)} new samples...")
    incremental_train(X_new, Y_new, W_new, new_round_ids)
    del X_new, Y_new, W_new
    gc.collect()
    print(f"[{_now()}] Retrain complete.\n")


def watch(interval_seconds=120, use_ml=False):
    with AstarClient() as client:
        submitted = load_submitted_rounds()
        mode = "ML ensemble" if use_ml else "heuristic"

        print(f"[{_now()}] Watcher started ({mode} mode). Polling every {interval_seconds}s.")
        print(f"[{_now()}] Already submitted for: {submitted or 'none'}")
        print(f"[{_now()}] Waiting for a new active round...\n")

        # Check for retraining opportunities on startup
        if use_ml:
            try:
                check_and_retrain(client)
            except Exception as e:
                print(f"[{_now()}] Retrain check error: {e}")

        while True:
            try:
                active = client.get_active_round()

                if active and active["id"] not in submitted:
                    round_id = active["id"]
                    print(f"\n[{_now()}] NEW ACTIVE ROUND DETECTED!")
                    print(f"  Round {active['round_number']} - {round_id}")
                    print(f"  Closes at: {active.get('closes_at', '?')}")
                    print(f"  Running {mode} pipeline...\n")

                    if use_ml:
                        run_round_ml(round_id)
                    else:
                        run_round_heuristic(round_id)

                    save_submitted_round(round_id)
                    submitted.add(round_id)
                    print(f"\n[{_now()}] Pipeline complete. Resuming watch.\n")
                    gc.collect()
                else:
                    status = "active (already submitted)" if active else "no active round"
                    print(f"[{_now()}] {status}", end="\r")

                    # Between rounds, check if any newly completed rounds need training
                    if use_ml and not active:
                        check_and_retrain(client)

            except KeyboardInterrupt:
                print(f"\n[{_now()}] Watcher stopped by user.")
                break
            except Exception as e:
                print(f"[{_now()}] Error: {e}")

            time.sleep(interval_seconds)


def _now():
    return datetime.now().strftime("%H:%M:%S")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch for new Astar Island rounds")
    parser.add_argument("--interval", type=int, default=120, help="Poll interval in seconds (default: 120)")
    parser.add_argument("--ml", action="store_true", help="Use ML ensemble predictor instead of heuristic")
    args = parser.parse_args()
    watch(args.interval, use_ml=args.ml)
