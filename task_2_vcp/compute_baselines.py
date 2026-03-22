"""
Compute data-driven baseline tables from ground truth of completed rounds.

Fetches ground truth for all completed rounds, buckets each cell by
(initial_terrain, distance_band, is_coastal, adjacent_forests), and averages
the GT probability vectors per bucket.

Outputs data/baseline_tables.json for use by predictor.py.

Usage:
  export ASTAR_TOKEN="your_jwt_token"
  python compute_baselines.py
"""
import json
import os
import numpy as np
from collections import defaultdict
from api_client import AstarClient
from map_analysis import analyze_initial_state
from config import (
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    NUM_CLASSES,
)


def collect_ground_truth(client):
    """Fetch ground truth for all completed rounds."""
    rounds = client.get_rounds()
    completed = [r for r in rounds if r["status"] == "completed"]
    completed.sort(key=lambda r: r["round_number"])

    all_data = []
    for r in completed:
        round_id = r["id"]
        rn = r["round_number"]
        print(f"Fetching Round {rn}...")

        detail = client.get_round_detail(round_id)
        seeds_count = detail["seeds_count"]
        analyses = [analyze_initial_state(state) for state in detail["initial_states"]]

        for seed_idx in range(seeds_count):
            try:
                data = client.get_analysis(round_id, seed_idx)
                gt = np.array(data["ground_truth"])
                all_data.append({
                    "round_number": rn,
                    "seed_idx": seed_idx,
                    "analysis": analyses[seed_idx],
                    "gt": gt,
                })
                print(f"  Seed {seed_idx}: OK ({gt.shape})")
            except Exception as e:
                print(f"  Seed {seed_idx}: failed ({e})")

    print(f"\nCollected {len(all_data)} seed datasets")
    return all_data


def compute_tables(all_data):
    """Compute average GT probability vectors per bucket."""
    # Buckets: key -> list of 6-class probability vectors
    # Land (Plains/Empty): ("land", "coastal"/"inland", dist) -> [vectors]
    # Forest: ("forest", "coastal"/"inland", dist) -> [vectors]
    # Settlement: ("settlement", "port"/"coastal"/"inland") -> [vectors]
    # Also: ("settlement", "port"/"coastal"/"inland", adj_forests_bin) -> [vectors]

    buckets = defaultdict(list)
    # Also track settlement rate per distance for calibration baseline
    sett_rate_by_dist = defaultdict(lambda: {"dynamic": 0, "total": 0})
    # Track survival stats
    survival_stats = {"survived": 0, "total": 0}
    # Track port rate for coastal cells
    port_stats_by_dist = defaultdict(lambda: {"port": 0, "total": 0})
    # Track ruin rate
    ruin_stats = {"ruin": 0, "total": 0}

    for entry in all_data:
        analysis = entry["analysis"]
        gt = entry["gt"]
        grid = analysis["grid"]
        H, W = analysis["H"], analysis["W"]
        dist_map = analysis["dist_to_settlement"]
        is_coastal = analysis["is_coastal"]
        adj_forests = analysis["adjacent_forests"]
        sett_density = analysis["settlement_density"]

        for y in range(H):
            for x in range(W):
                initial = grid[y, x]
                gt_vec = gt[y, x]

                # Skip static cells
                if initial in (OCEAN, MOUNTAIN):
                    continue

                d = int(dist_map[y, x])
                coastal = bool(is_coastal[y, x])
                coast_key = "coastal" if coastal else "inland"
                af = int(adj_forests[y, x])
                af_bin = min(af, 3)  # bin: 0, 1, 2, 3+
                sd = float(sett_density[y, x])
                sd_bin = "low" if sd <= 1 else ("mid" if sd <= 3 else "high")

                # Ruin stats (all dynamic cells)
                ruin_stats["total"] += 1
                ruin_stats["ruin"] += gt_vec[3]  # P(ruin)

                if initial in (PLAINS, EMPTY):
                    d_capped = min(d, 10)
                    buckets[("land", coast_key, d_capped)].append(gt_vec)
                    # Also bucket by adjacent forests
                    buckets[("land", coast_key, d_capped, f"af{af_bin}")].append(gt_vec)
                    # Settlement density
                    buckets[("land", coast_key, d_capped, f"sd{sd_bin}")].append(gt_vec)

                    # Settlement rate for calibration
                    if 1 <= d <= 8:
                        is_dynamic = gt_vec[1] + gt_vec[2] + gt_vec[3]  # P(sett) + P(port) + P(ruin)
                        sett_rate_by_dist[d]["dynamic"] += is_dynamic
                        sett_rate_by_dist[d]["total"] += 1

                    # Port stats for coastal
                    if coastal and 1 <= d <= 8:
                        port_stats_by_dist[d]["port"] += gt_vec[2]
                        port_stats_by_dist[d]["total"] += 1

                elif initial == FOREST:
                    d_capped = min(d, 10)
                    buckets[("forest", coast_key, d_capped)].append(gt_vec)
                    buckets[("forest", coast_key, d_capped, f"af{af_bin}")].append(gt_vec)

                elif initial in (SETTLEMENT, PORT):
                    if initial == PORT:
                        stype = "port"
                    elif coastal:
                        stype = "coastal"
                    else:
                        stype = "inland"
                    buckets[("settlement", stype)].append(gt_vec)
                    buckets[("settlement", stype, f"af{af_bin}")].append(gt_vec)
                    buckets[("settlement", stype, f"sd{sd_bin}")].append(gt_vec)

                    # Survival stats
                    survival_stats["total"] += 1
                    survival_stats["survived"] += gt_vec[1] + gt_vec[2]  # P(sett) + P(port)

    # Average each bucket
    tables = {}
    for key, vectors in buckets.items():
        if len(vectors) >= 5:  # minimum samples
            avg = np.mean(vectors, axis=0)
            tables[str(key)] = {
                "probs": avg.tolist(),
                "n": len(vectors),
            }

    # Settlement rate baseline
    baseline_sett_rate = {}
    for d in range(1, 9):
        stats = sett_rate_by_dist[d]
        if stats["total"] > 0:
            baseline_sett_rate[d] = stats["dynamic"] / stats["total"]

    # Survival baseline
    survival_baseline = survival_stats["survived"] / max(survival_stats["total"], 1)

    # Port rate baseline by distance
    port_rate_baseline = {}
    for d in range(1, 9):
        stats = port_stats_by_dist[d]
        if stats["total"] > 0:
            port_rate_baseline[d] = stats["port"] / stats["total"]

    # Ruin rate baseline
    ruin_baseline = ruin_stats["ruin"] / max(ruin_stats["total"], 1)

    return tables, baseline_sett_rate, survival_baseline, port_rate_baseline, ruin_baseline


def main():
    client = AstarClient()
    all_data = collect_ground_truth(client)

    if not all_data:
        print("No ground truth data available!")
        return

    tables, sett_rate, survival_bl, port_rate, ruin_bl = compute_tables(all_data)

    # Print summary
    print(f"\n{'='*60}")
    print("BASELINE TABLES SUMMARY")
    print(f"{'='*60}")

    print(f"\nSettlement rate by distance (for calibration):")
    for d in sorted(sett_rate):
        print(f"  d={d}: {sett_rate[d]:.4f}")

    print(f"\nSurvival baseline: {survival_bl:.4f}")
    print(f"Ruin baseline: {ruin_bl:.4f}")

    print(f"\nPort rate by distance (coastal cells):")
    for d in sorted(port_rate):
        print(f"  d={d}: {port_rate[d]:.4f}")

    # Print key prior tables
    print(f"\nKey prior tables (avg GT probability vectors):")
    for terrain_type in ["land", "forest", "settlement"]:
        print(f"\n  {terrain_type.upper()}:")
        for key_str, val in sorted(tables.items()):
            key_tuple = eval(key_str)
            if key_tuple[0] == terrain_type and len(key_tuple) <= 3:
                probs = [f"{p:.3f}" for p in val["probs"]]
                print(f"    {key_str}: [{', '.join(probs)}] (n={val['n']})")

    # Save to file
    output = {
        "tables": tables,
        "baseline_settlement_rate": {str(k): v for k, v in sett_rate.items()},
        "survival_baseline": survival_bl,
        "port_rate_baseline": {str(k): v for k, v in port_rate.items()},
        "ruin_baseline": ruin_bl,
    }
    os.makedirs("data", exist_ok=True)
    with open("data/baseline_tables.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to data/baseline_tables.json")


if __name__ == "__main__":
    main()
