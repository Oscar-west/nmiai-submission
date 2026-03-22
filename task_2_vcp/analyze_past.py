"""
Post-round analysis: fetch ground truth, compare with predictions, extract learnings.

Usage:
  export ASTAR_TOKEN="your_jwt_token"
  python analyze_past.py                  # analyze all completed rounds
  python analyze_past.py <round_id>       # analyze specific round
"""
import sys
import json
import numpy as np
from api_client import AstarClient
from map_analysis import analyze_initial_state
from config import NUM_CLASSES


def analyze_round(client, round_id, round_number=None):
    """Fetch ground truth and analyze prediction quality for a completed round."""
    label = f"Round {round_number}" if round_number else round_id[:8]
    print(f"\n{'='*60}")
    print(f"Analyzing {label}")
    print(f"{'='*60}")

    # Fetch round detail for initial states
    detail = client.get_round_detail(round_id)
    seeds_count = detail["seeds_count"]
    H, W = detail["map_height"], detail["map_width"]

    for seed_idx in range(seeds_count):
        try:
            data = client.get_analysis(round_id, seed_idx)
        except Exception as e:
            print(f"  Seed {seed_idx}: could not fetch analysis ({e})")
            continue

        score = data.get("score")
        print(f"\n  Seed {seed_idx}: score = {score}")

        if data.get("ground_truth") is None or data.get("prediction") is None:
            print("    No prediction or ground truth available")
            continue

        gt = np.array(data["ground_truth"])     # H×W×6
        pred = np.array(data["prediction"])      # H×W×6
        initial = np.array(data.get("initial_grid", detail["initial_states"][seed_idx]["grid"]))

        _analyze_seed(gt, pred, initial, H, W)

    # Save analysis data
    client.save_round_data(round_id, {"round_id": round_id, "analyzed": True}, "analysis_meta.json")


def _analyze_seed(gt, pred, initial_grid, H, W):
    """Detailed comparison of ground truth vs prediction for one seed."""
    # Compute per-cell entropy of ground truth
    gt_clipped = np.clip(gt, 1e-10, 1.0)
    entropy = -np.sum(gt * np.log(gt_clipped), axis=-1)

    # Identify dynamic cells (entropy > 0.1)
    dynamic_mask = entropy > 0.1
    n_dynamic = dynamic_mask.sum()
    print(f"    Dynamic cells (entropy > 0.1): {n_dynamic} / {H*W}")

    if n_dynamic == 0:
        return

    # KL divergence per cell
    pred_clipped = np.clip(pred, 1e-10, 1.0)
    kl = np.sum(gt * np.log(gt_clipped / pred_clipped), axis=-1)

    # Weighted KL (same as scoring formula)
    weighted_kl = np.sum(entropy[dynamic_mask] * kl[dynamic_mask]) / np.sum(entropy[dynamic_mask])
    computed_score = max(0, min(100, 100 * np.exp(-3 * weighted_kl)))
    print(f"    Computed score: {computed_score:.1f}")
    print(f"    Avg entropy (dynamic cells): {entropy[dynamic_mask].mean():.3f}")
    print(f"    Avg KL (dynamic cells): {kl[dynamic_mask].mean():.4f}")

    # Breakdown by initial terrain type
    terrain_labels = {0: "Empty", 1: "Settlement", 2: "Port", 4: "Forest", 10: "Ocean", 11: "Plains", 5: "Mountain", 3: "Ruin"}
    print(f"\n    Per-terrain breakdown (dynamic cells only):")
    for terrain_code in [0, 1, 2, 3, 4, 11]:
        mask = (initial_grid == terrain_code) & dynamic_mask
        n = mask.sum()
        if n == 0:
            continue
        avg_kl = kl[mask].mean()
        avg_entropy = entropy[mask].mean()
        name = terrain_labels.get(terrain_code, f"code_{terrain_code}")
        print(f"      {name:12s}: {n:4d} cells, avg_KL={avg_kl:.4f}, avg_entropy={avg_entropy:.3f}")

    # Argmax accuracy on dynamic cells
    gt_argmax = gt.argmax(axis=-1)
    pred_argmax = pred.argmax(axis=-1)
    accuracy = (gt_argmax[dynamic_mask] == pred_argmax[dynamic_mask]).mean()
    print(f"\n    Argmax accuracy (dynamic cells): {accuracy:.1%}")

    # Class-level confusion (what we predicted vs what ground truth says)
    class_names = ["Empty", "Settl", "Port", "Ruin", "Forest", "Mount"]
    print(f"\n    GT argmax distribution (dynamic):")
    for cls in range(NUM_CLASSES):
        count = (gt_argmax[dynamic_mask] == cls).sum()
        if count > 0:
            avg_gt_prob = gt[:, :, cls][dynamic_mask].mean()
            avg_pred_prob = pred[:, :, cls][dynamic_mask].mean()
            print(f"      {class_names[cls]:8s}: {count:4d} cells, avg_gt_prob={avg_gt_prob:.3f}, avg_pred_prob={avg_pred_prob:.3f}")


def main(round_id=None):
    client = AstarClient()

    if round_id:
        analyze_round(client, round_id)
    else:
        # Analyze all completed rounds
        rounds = client.get_rounds()
        completed = [r for r in rounds if r["status"] in ("completed", "scoring")]
        if not completed:
            print("No completed rounds found.")
            return
        for r in completed:
            analyze_round(client, r["id"], r["round_number"])


if __name__ == "__main__":
    rid = sys.argv[1] if len(sys.argv) > 1 else None
    main(rid)
