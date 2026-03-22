"""
Extract settlement-level features from simulation observations.

Settlement stats (population, food, wealth, defense, owner_id) are returned
by each simulate query but were previously unused. These features capture
per-round hidden parameters and local spatial dynamics.
"""
import numpy as np
from collections import defaultdict


def extract_round_level_features(observations):
    """
    Compute round-level aggregate settlement features from all observations.
    Returns dict of 6 features (same value for every cell in the round).
    """
    all_pop = []
    all_food = []
    all_wealth = []
    all_defense = []
    all_owners = set()
    port_count = 0
    total_count = 0

    for obs in observations:
        for s in obs.get("settlements", []):
            if not s.get("alive", True):
                continue
            all_pop.append(s.get("population", 1.0))
            all_food.append(s.get("food", 0.5))
            all_wealth.append(s.get("wealth", 0.0))
            all_defense.append(s.get("defense", 1.0))
            if "owner_id" in s:
                all_owners.add(s["owner_id"])
            if s.get("has_port", False):
                port_count += 1
            total_count += 1

    if total_count == 0:
        return {
            "sett_avg_food": 0.5, "sett_avg_pop": 1.0,
            "sett_avg_wealth": 0.0, "sett_avg_defense": 1.0,
            "sett_faction_count": 1, "sett_port_ratio": 0.0,
        }

    return {
        "sett_avg_food": np.mean(all_food),
        "sett_avg_pop": np.mean(all_pop),
        "sett_avg_wealth": np.mean(all_wealth),
        "sett_avg_defense": np.mean(all_defense),
        "sett_faction_count": len(all_owners),
        "sett_port_ratio": port_count / total_count,
    }


def extract_spatial_features(observations, seed_idx, H, W):
    """
    Compute per-cell spatial settlement features for one seed.
    Pools settlements across all observations for this seed.

    Returns dict of 5 arrays, each (H, W):
      nearest_sett_food, nearest_sett_pop, local_faction_diversity,
      local_avg_food_r5, local_sett_count_r5
    """
    # Collect all settlement observations for this seed
    # Pool across observations (different sim_seeds are valid samples)
    sett_data = defaultdict(list)  # (y, x) -> list of {food, pop, owner_id, ...}

    for obs in observations:
        if obs.get("seed_index") != seed_idx:
            continue
        for s in obs.get("settlements", []):
            if not s.get("alive", True):
                continue
            sy, sx = s.get("y", 0), s.get("x", 0)
            sett_data[(sy, sx)].append({
                "food": s.get("food", 0.5),
                "pop": s.get("population", 1.0),
                "owner_id": s.get("owner_id", -1),
            })

    # Average stats per position
    sett_avg = {}  # (y, x) -> {food, pop, owners}
    for (sy, sx), entries in sett_data.items():
        sett_avg[(sy, sx)] = {
            "food": np.mean([e["food"] for e in entries]),
            "pop": np.mean([e["pop"] for e in entries]),
            "owners": set(e["owner_id"] for e in entries),
        }

    positions = list(sett_avg.keys())

    # Initialize output arrays
    nearest_food = np.full((H, W), 0.5)
    nearest_pop = np.full((H, W), 1.0)
    faction_div = np.zeros((H, W))
    avg_food_r5 = np.full((H, W), 0.5)
    sett_count_r5 = np.zeros((H, W))

    if not positions:
        return {
            "nearest_sett_food": nearest_food,
            "nearest_sett_pop": nearest_pop,
            "local_faction_diversity": faction_div,
            "local_avg_food_r5": avg_food_r5,
            "local_sett_count_r5": sett_count_r5,
        }

    # New arrays for additional features
    nearest_wealth = np.zeros((H, W))
    nearest_defense = np.full((H, W), 1.0)
    nearest_food_deficit = np.zeros((H, W))
    avg_defense_r5 = np.full((H, W), 1.0)
    max_wealth_r5 = np.zeros((H, W))
    same_faction_r5 = np.zeros((H, W))
    rival_faction_r5 = np.zeros((H, W))
    faction_boundary_dist = np.full((H, W), 20.0)

    # Compute round-level avg food for deficit calculation
    all_foods = [stats["food"] for stats in sett_avg.values()]
    round_avg_food = np.mean(all_foods) if all_foods else 0.5

    # Extend sett_data to include wealth/defense/owner
    sett_ext = {}
    for (sy, sx), entries in sett_data.items():
        sett_ext[(sy, sx)] = {
            "food": np.mean([e["food"] for e in entries]),
            "pop": np.mean([e["pop"] for e in entries]),
            "owners": set(e["owner_id"] for e in entries),
            "wealth": 0.0,
            "defense": 1.0,
        }

    # Re-extract wealth/defense from raw observations
    for obs in observations:
        if obs.get("seed_index") != seed_idx:
            continue
        for s in obs.get("settlements", []):
            if not s.get("alive", True):
                continue
            sy, sx = s.get("y", 0), s.get("x", 0)
            if (sy, sx) in sett_ext:
                sett_ext[(sy, sx)]["wealth"] = max(
                    sett_ext[(sy, sx)]["wealth"],
                    s.get("wealth", 0.0)
                )
                sett_ext[(sy, sx)]["defense"] = s.get("defense", 1.0)

    # For each cell, compute nearest settlement and neighborhood features
    for y in range(H):
        for x in range(W):
            best_dist = 999
            best_food = 0.5
            best_pop = 1.0
            best_wealth = 0.0
            best_defense = 1.0

            r5_foods = []
            r5_defenses = []
            r5_owners = set()
            r5_count = 0
            r5_max_wealth = 0.0

            # Track per-faction settlements for same/rival count
            r5_faction_counts = defaultdict(int)

            for (sy, sx), stats in sett_ext.items():
                d = abs(y - sy) + abs(x - sx)

                if d < best_dist:
                    best_dist = d
                    best_food = stats["food"]
                    best_pop = stats["pop"]
                    best_wealth = stats["wealth"]
                    best_defense = stats["defense"]

                if d <= 5:
                    r5_foods.append(stats["food"])
                    r5_defenses.append(stats["defense"])
                    r5_owners.update(stats["owners"])
                    r5_count += 1
                    r5_max_wealth = max(r5_max_wealth, stats["wealth"])
                    for oid in stats["owners"]:
                        r5_faction_counts[oid] += 1

            nearest_food[y, x] = best_food
            nearest_pop[y, x] = best_pop
            nearest_wealth[y, x] = best_wealth
            nearest_defense[y, x] = best_defense
            nearest_food_deficit[y, x] = round_avg_food - best_food
            faction_div[y, x] = len(r5_owners)
            if r5_foods:
                avg_food_r5[y, x] = np.mean(r5_foods)
            if r5_defenses:
                avg_defense_r5[y, x] = np.mean(r5_defenses)
            sett_count_r5[y, x] = r5_count
            max_wealth_r5[y, x] = r5_max_wealth

            # Faction conflict: find dominant faction, count same vs rival
            if r5_faction_counts:
                # Find nearest settlement's primary owner
                if best_dist < 999 and (y, x) != (999, 999):
                    nearest_pos = min(sett_ext.keys(), key=lambda p: abs(y - p[0]) + abs(x - p[1]))
                    nearest_owners = sett_ext[nearest_pos]["owners"]
                    primary_owner = next(iter(nearest_owners)) if nearest_owners else -1

                    same_count = r5_faction_counts.get(primary_owner, 0)
                    rival_count = r5_count - same_count
                    same_faction_r5[y, x] = same_count
                    rival_faction_r5[y, x] = rival_count

            # Faction boundary distance: distance to nearest settlement with different owner
            if best_dist < 999:
                nearest_pos = min(sett_ext.keys(), key=lambda p: abs(y - p[0]) + abs(x - p[1]))
                primary_owner = next(iter(sett_ext[nearest_pos]["owners"])) if sett_ext[nearest_pos]["owners"] else -1
                for (sy, sx), stats in sett_ext.items():
                    if not stats["owners"].issubset({primary_owner}):
                        d = abs(y - sy) + abs(x - sx)
                        faction_boundary_dist[y, x] = min(faction_boundary_dist[y, x], d)

    return {
        "nearest_sett_food": nearest_food,
        "nearest_sett_pop": nearest_pop,
        "local_faction_diversity": faction_div,
        "local_avg_food_r5": avg_food_r5,
        "local_sett_count_r5": sett_count_r5,
        # New features
        "nearest_sett_wealth": nearest_wealth,
        "nearest_sett_defense": nearest_defense,
        "nearest_food_deficit": nearest_food_deficit,
        "avg_defense_r5": avg_defense_r5,
        "max_wealth_r5": max_wealth_r5,
        "same_faction_r5": same_faction_r5,
        "rival_faction_r5": rival_faction_r5,
        "faction_boundary_dist": faction_boundary_dist,
    }
