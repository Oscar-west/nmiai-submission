import json
import os
import numpy as np
from config import (
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    TERRAIN_TO_CLASS, NUM_CLASSES, PROB_FLOOR,
    CLASS_EMPTY, CLASS_SETTLEMENT, CLASS_PORT, CLASS_RUIN, CLASS_FOREST, CLASS_MOUNTAIN,
)
from map_analysis import classify_cell


# Load data-driven baselines from compute_baselines.py output
_BASELINES_PATH = os.path.join(os.path.dirname(__file__), "data", "baseline_tables.json")


def _load_baselines():
    """Load precomputed baseline tables. Returns None if file doesn't exist."""
    if not os.path.exists(_BASELINES_PATH):
        return None
    with open(_BASELINES_PATH) as f:
        return json.load(f)


_BASELINES = _load_baselines()

# Data-driven baseline settlement rates (from R1-R8 ground truth)
if _BASELINES:
    BASELINE_SETTLEMENT_RATE = {int(k): v for k, v in _BASELINES["baseline_settlement_rate"].items()}
    SURVIVAL_BASELINE = _BASELINES["survival_baseline"]  # 0.295
    RUIN_BASELINE = _BASELINES["ruin_baseline"]  # 0.013
    PORT_RATE_BASELINE = {int(k): v for k, v in _BASELINES["port_rate_baseline"].items()}
else:
    # Fallback to old R1-R2 values
    BASELINE_SETTLEMENT_RATE = {
        1: 0.25, 2: 0.23, 3: 0.22, 4: 0.19,
        5: 0.15, 6: 0.11, 7: 0.09, 8: 0.07,
    }
    SURVIVAL_BASELINE = 0.44
    RUIN_BASELINE = 0.02
    PORT_RATE_BASELINE = {d: 0.14 for d in range(1, 9)}


def _get_baseline_prior(terrain_type, coast_key, dist):
    """Look up data-driven baseline prior from precomputed tables."""
    if _BASELINES is None:
        return None
    key = str((terrain_type, coast_key, dist))
    entry = _BASELINES["tables"].get(key)
    if entry and entry["n"] >= 10:
        return np.array(entry["probs"])
    return None


class Predictor:
    def __init__(self, blend_k=20.0):
        # observations[seed_idx][(y, x)] = list of observed terrain codes
        self.observations = {}
        self.blend_k = blend_k  # observation blending strength (higher = trust prior more)
        # Calibration factors (1.0 = baseline average from all rounds)
        self.expansion_factor = 1.0   # global fallback
        self.expansion_close = 1.0    # d=1-3 expansion (band-level fallback)
        self.expansion_mid = 1.0      # d=4-6 expansion
        self.expansion_far = 1.0      # d=7+ expansion
        # Per-distance expansion factors (more precise than bands)
        self.expansion_per_dist = {}  # d -> factor
        self.forest_expansion_per_dist = {}  # d -> factor (forest-specific)
        self.survival_factor = 1.0    # how well initial settlements survive
        self.port_factor = 1.0        # how often coastal cells become ports
        self.ruin_factor = 1.0        # how often things become ruins

    def add_observation(self, seed_idx, viewport_x, viewport_y, grid_data, settlements=None):
        """
        Store terrain observations from a simulate query.
        grid_data is a 2D list (viewport_h × viewport_w) of terrain codes.
        """
        if seed_idx not in self.observations:
            self.observations[seed_idx] = {}

        for row_i, row in enumerate(grid_data):
            for col_i, terrain in enumerate(row):
                y = viewport_y + row_i
                x = viewport_x + col_i
                key = (y, x)
                if key not in self.observations[seed_idx]:
                    self.observations[seed_idx][key] = []
                self.observations[seed_idx][key].append(terrain)

    def calibrate(self, analyses):
        """
        Estimate hidden parameters from observations across ALL seeds.
        Pools data because hidden params are shared within a round.
        Must be called after all observations are collected, before build_prediction.
        """
        # Counters for expansion_factor (Plains colonization)
        plains_dynamic = 0
        plains_total = 0
        plains_baseline = 0

        # Counters for survival_factor (initial settlements still alive)
        sett_survived = 0  # observed as Settlement or Port
        sett_total = 0     # total initial settlement cells observed

        # Counters for port_factor (coastal cells becoming ports)
        coastal_ports = 0
        coastal_total = 0

        # Counters for ruin_factor
        ruin_count = 0
        dynamic_total = 0

        for seed_idx, seed_obs in self.observations.items():
            if seed_idx >= len(analyses):
                continue
            grid = analyses[seed_idx]["grid"]
            dist_map = analyses[seed_idx]["dist_to_settlement"]
            is_coastal = analyses[seed_idx]["is_coastal"]

            for (y, x), terrain_list in seed_obs.items():
                initial = grid[y, x]

                for terrain_code in terrain_list:
                    cls = classify_cell(terrain_code)

                    # --- Expansion: Plains cells at d=1-8 ---
                    if initial in (PLAINS, EMPTY):
                        d = int(dist_map[y, x])
                        if 1 <= d <= 8:
                            is_dynamic = cls in (CLASS_SETTLEMENT, CLASS_PORT, CLASS_RUIN)
                            plains_dynamic += is_dynamic
                            plains_total += 1
                            plains_baseline += BASELINE_SETTLEMENT_RATE.get(d, 0.05)

                    # --- Survival: initial Settlement/Port cells ---
                    if initial in (SETTLEMENT, PORT):
                        sett_total += 1
                        if cls in (CLASS_SETTLEMENT, CLASS_PORT):
                            sett_survived += 1

                    # --- Port: coastal non-ocean cells near settlements ---
                    if is_coastal[y, x] and initial not in (OCEAN, MOUNTAIN) and dist_map[y, x] <= 5:
                        coastal_total += 1
                        if cls == CLASS_PORT:
                            coastal_ports += 1

                    # --- Ruin: any dynamic cell ---
                    if initial not in (OCEAN, MOUNTAIN):
                        dynamic_total += 1
                        if cls == CLASS_RUIN:
                            ruin_count += 1

        # Compute per-distance expansion factors AND band-level factors
        band_obs = {"close": 0, "mid": 0, "far": 0}
        band_total = {"close": 0, "mid": 0, "far": 0}
        band_baseline = {"close": 0, "mid": 0, "far": 0}
        dist_obs = {}    # d -> count of dynamic cells
        dist_total = {}  # d -> total cells

        for seed_idx, seed_obs in self.observations.items():
            if seed_idx >= len(analyses):
                continue
            grid = analyses[seed_idx]["grid"]
            dist_map = analyses[seed_idx]["dist_to_settlement"]

            for (y, x), terrain_list in seed_obs.items():
                initial = grid[y, x]
                if initial not in (PLAINS, EMPTY):
                    continue
                d = int(dist_map[y, x])
                if d < 1 or d > 8:
                    continue

                if d <= 3:
                    band = "close"
                elif d <= 6:
                    band = "mid"
                else:
                    band = "far"

                for terrain_code in terrain_list:
                    cls = classify_cell(terrain_code)
                    is_dynamic = cls in (CLASS_SETTLEMENT, CLASS_PORT, CLASS_RUIN)
                    band_obs[band] += is_dynamic
                    band_total[band] += 1
                    band_baseline[band] += BASELINE_SETTLEMENT_RATE.get(d, 0.05)
                    # Per-distance counting
                    dist_obs[d] = dist_obs.get(d, 0) + is_dynamic
                    dist_total[d] = dist_total.get(d, 0) + 1

        # Band-level factors (fallback)
        for band_name, attr_name in [("close", "expansion_close"), ("mid", "expansion_mid"), ("far", "expansion_far")]:
            if band_total[band_name] >= 10 and band_baseline[band_name] > 0:
                obs_r = band_obs[band_name] / band_total[band_name]
                base_r = band_baseline[band_name] / band_total[band_name]
                setattr(self, attr_name, np.clip(obs_r / max(base_r, 0.01), 0.02, 5.0))

        # Per-distance factors (more precise, used when enough samples)
        for d in range(1, 9):
            baseline = BASELINE_SETTLEMENT_RATE.get(d, 0.05)
            n = dist_total.get(d, 0)
            if n >= 50 and baseline > 0:  # need sufficient samples
                obs_rate = dist_obs.get(d, 0) / n
                self.expansion_per_dist[d] = np.clip(obs_rate / max(baseline, 0.01), 0.02, 5.0)

        # Global fallback (for methods that use single factor)
        if plains_total >= 20 and plains_baseline > 0:
            obs_rate = plains_dynamic / plains_total
            base_rate = plains_baseline / plains_total
            self.expansion_factor = np.clip(obs_rate / max(base_rate, 0.01), 0.02, 5.0)

        per_dist_str = " ".join(f"d{d}={self.expansion_per_dist[d]:.2f}" for d in sorted(self.expansion_per_dist))
        print(f"  expansion: close={self.expansion_close:.2f} mid={self.expansion_mid:.2f} far={self.expansion_far:.2f} global={self.expansion_factor:.2f}")
        print(f"  per-dist: {per_dist_str or 'none (insufficient samples)'}")

        # Forest-specific expansion factors
        FOREST_BASELINE_RATE = {
            1: 0.230, 2: 0.200, 3: 0.151, 4: 0.123,
            5: 0.088, 6: 0.070, 7: 0.051, 8: 0.038,
        }
        forest_dist_obs = {}
        forest_dist_total = {}
        for seed_idx, seed_obs in self.observations.items():
            if seed_idx >= len(analyses):
                continue
            grid = analyses[seed_idx]["grid"]
            dist_map = analyses[seed_idx]["dist_to_settlement"]
            for (y, x), terrain_list in seed_obs.items():
                if grid[y, x] != FOREST:
                    continue
                d = int(dist_map[y, x])
                if d < 1 or d > 8:
                    continue
                for terrain_code in terrain_list:
                    cls = classify_cell(terrain_code)
                    is_dynamic = cls in (CLASS_SETTLEMENT, CLASS_PORT, CLASS_RUIN)
                    forest_dist_obs[d] = forest_dist_obs.get(d, 0) + is_dynamic
                    forest_dist_total[d] = forest_dist_total.get(d, 0) + 1

        for d in range(1, 9):
            baseline = FOREST_BASELINE_RATE.get(d, 0.05)
            n = forest_dist_total.get(d, 0)
            if n >= 30 and baseline > 0:
                obs_rate = forest_dist_obs.get(d, 0) / n
                self.forest_expansion_per_dist[d] = np.clip(obs_rate / max(baseline, 0.01), 0.02, 5.0)

        forest_dist_str = " ".join(f"d{d}={self.forest_expansion_per_dist[d]:.2f}" for d in sorted(self.forest_expansion_per_dist))
        print(f"  forest-exp: {forest_dist_str or 'none (insufficient samples)'}")

        # Survival factor
        if sett_total >= 5:
            raw = np.clip((sett_survived / sett_total) / SURVIVAL_BASELINE, 0.02, 3.0)
            self.survival_factor = raw
        print(f"  survival={self.survival_factor:.2f} ({sett_survived}/{sett_total})")

        # Port factor: compare observed port rate to baseline
        # Baseline port rate among all coastal non-ocean cells within d<=5 (from R1-R8 GT)
        baseline_port_rate = 0.077
        if coastal_total >= 10:
            obs_port_rate = coastal_ports / coastal_total
            self.port_factor = np.clip(obs_port_rate / max(baseline_port_rate, 0.01), 0.1, 3.0)
        print(f"  port_factor={self.port_factor:.2f} ({coastal_ports}/{coastal_total})")

        # Ruin factor
        if dynamic_total >= 20:
            obs_ruin_rate = ruin_count / dynamic_total
            self.ruin_factor = np.clip(obs_ruin_rate / max(RUIN_BASELINE, 0.005), 0.1, 5.0)
        print(f"  ruin_factor={self.ruin_factor:.2f} ({ruin_count}/{dynamic_total})")

    def build_prediction(self, seed_idx, analysis):
        """
        Build H×W×6 probability tensor for one seed.

        Combines:
          A) Static priors from initial grid
          B) Empirical observations from queries
          C) Heuristic priors calibrated from past round ground truths
        """
        H, W = analysis["H"], analysis["W"]
        grid = analysis["grid"]
        prediction = np.zeros((H, W, NUM_CLASSES))

        for y in range(H):
            for x in range(W):
                prediction[y, x] = self._predict_cell(
                    y, x, seed_idx, grid[y, x], analysis
                )

        return prediction

    def _predict_cell(self, y, x, seed_idx, initial_terrain, analysis):
        """Predict probability distribution for a single cell."""

        # ── A) Static cells: near-certain prediction ──────────────────
        if initial_terrain == OCEAN:
            return self._apply_floor(self._one_hot(CLASS_EMPTY, 0.98))

        if initial_terrain == MOUNTAIN:
            return self._apply_floor(self._one_hot(CLASS_MOUNTAIN, 0.98))

        # ── B) Get empirical observations if available ────────────────
        obs = self._get_observation_counts(seed_idx, y, x)

        # ── C) Terrain-specific prior ─────────────────────────────────
        if initial_terrain == FOREST:
            prior = self._prior_for_forest(y, x, analysis)
        elif initial_terrain in (SETTLEMENT, PORT):
            prior = self._prior_for_settlement(y, x, initial_terrain, analysis)
        else:
            # Plains or Empty
            prior = self._prior_for_land(y, x, analysis)

        # Blend empirical observations with prior
        if obs is not None:
            empirical = self._laplace_smooth(obs, alpha=0.1)
            n_obs = sum(obs)
            weight_obs = n_obs / (n_obs + self.blend_k)
            combined = weight_obs * empirical + (1 - weight_obs) * prior
        else:
            combined = prior

        return self._apply_floor(combined)

    # ── Priors from data-driven baseline tables ────────────────────────

    def _get_ef(self, dist):
        """Get expansion factor for a given distance. Uses per-distance if available, else band."""
        d = int(dist)
        if d in self.expansion_per_dist:
            return self.expansion_per_dist[d]
        if d <= 3:
            return self.expansion_close
        elif d <= 6:
            return self.expansion_mid
        else:
            return self.expansion_far

    def _get_forest_ef(self, dist):
        """Get expansion factor for forest cells. Uses forest-specific if available, else general."""
        d = int(dist)
        if d in self.forest_expansion_per_dist:
            return self.forest_expansion_per_dist[d]
        return self._get_ef(dist)  # fallback to land expansion

    def _prior_for_forest(self, y, x, analysis):
        """Forest cell prior using data-driven baselines, adjusted by expansion factor."""
        dist = analysis["dist_to_settlement"][y, x]
        is_coastal = analysis["is_coastal"][y, x]
        d = min(int(dist), 10)
        ef = self._get_forest_ef(dist)
        coast_key = "coastal" if is_coastal else "inland"

        # Try data-driven baseline
        base = _get_baseline_prior("forest", coast_key, d)
        if base is None:
            base = np.array([0.005, 0.005, 0.001, 0.001, 0.985, 0.0])

        # Scale dynamic classes by calibration factors
        probs = base.copy()
        probs[CLASS_SETTLEMENT] = base[CLASS_SETTLEMENT] * ef
        if is_coastal:
            probs[CLASS_PORT] = base[CLASS_PORT] * ef * np.sqrt(self.port_factor)
        probs[CLASS_RUIN] = base[CLASS_RUIN] * ef * np.sqrt(self.ruin_factor)

        # Rebalance: redistribute to forest (dominant) and empty
        dynamic_sum = probs[CLASS_SETTLEMENT] + probs[CLASS_PORT] + probs[CLASS_RUIN]
        remainder = max(0.1, 1.0 - dynamic_sum - probs[CLASS_MOUNTAIN])
        base_empty = base[CLASS_EMPTY]
        base_forest = base[CLASS_FOREST]
        base_both = base_empty + base_forest
        if base_both > 0:
            forest_share = base_forest / base_both
            probs[CLASS_FOREST] = max(0.10, remainder * forest_share)
            probs[CLASS_EMPTY] = max(0.02, remainder * (1 - forest_share))
        else:
            probs[CLASS_FOREST] = max(0.10, remainder)

        return probs

    def _prior_for_settlement(self, y, x, initial_terrain, analysis):
        """Settlement/Port cell prior using data-driven baselines."""
        is_coastal = analysis["is_coastal"][y, x]
        is_port = (initial_terrain == PORT)
        sf = self.survival_factor
        rf = self.ruin_factor
        pf = self.port_factor
        adj_forests = min(int(analysis["adjacent_forests"][y, x]), 3)

        if is_port:
            stype = "port"
        elif is_coastal:
            stype = "coastal"
        else:
            stype = "inland"

        # Try adjacent-forest-specific baseline first, then fall back to general
        base = None
        if _BASELINES:
            af_key = str(("settlement", stype, f"af{adj_forests}"))
            af_entry = _BASELINES["tables"].get(af_key)
            if af_entry and af_entry["n"] >= 15:
                base = np.array(af_entry["probs"])
            else:
                gen_key = str(("settlement", stype))
                gen_entry = _BASELINES["tables"].get(gen_key)
                if gen_entry and gen_entry["n"] >= 5:
                    base = np.array(gen_entry["probs"])
        if base is None:
            if is_port:
                base = np.array([0.484, 0.089, 0.173, 0.022, 0.232, 0.0])
            elif is_coastal:
                base = np.array([0.519, 0.074, 0.158, 0.015, 0.234, 0.0])
            else:
                base = np.array([0.460, 0.298, 0.0, 0.026, 0.215, 0.0])

        # Scale settlement/port survival by survival_factor, ruin by ruin_factor
        probs = base.copy()
        probs[CLASS_SETTLEMENT] = base[CLASS_SETTLEMENT] * sf
        probs[CLASS_PORT] = base[CLASS_PORT] * sf * pf
        probs[CLASS_RUIN] = base[CLASS_RUIN] * rf

        # Rebalance: redistribute to empty and forest
        dynamic_sum = probs[CLASS_SETTLEMENT] + probs[CLASS_PORT] + probs[CLASS_RUIN]
        remainder = max(0.1, 1.0 - dynamic_sum - probs[CLASS_MOUNTAIN])
        base_empty = base[CLASS_EMPTY]
        base_forest = base[CLASS_FOREST]
        base_both = base_empty + base_forest
        if base_both > 0:
            empty_share = base_empty / base_both
            probs[CLASS_EMPTY] = max(0.05, remainder * empty_share)
            probs[CLASS_FOREST] = max(0.02, remainder * (1 - empty_share))
        else:
            probs[CLASS_EMPTY] = max(0.05, remainder)

        return probs

    def _prior_for_land(self, y, x, analysis):
        """Plains/Empty cell prior using data-driven baselines, adjusted by expansion factor."""
        dist = analysis["dist_to_settlement"][y, x]
        is_coastal = analysis["is_coastal"][y, x]
        d = min(int(dist), 10)
        ef = self._get_ef(dist)
        coast_key = "coastal" if is_coastal else "inland"

        # Try data-driven baseline
        base = _get_baseline_prior("land", coast_key, d)
        if base is None:
            base = np.array([0.985, 0.005, 0.001, 0.001, 0.005, 0.0])

        # Scale dynamic classes by calibration factors
        # Ruin probability scales with expansion but less aggressively (sqrt dampening)
        probs = base.copy()
        probs[CLASS_SETTLEMENT] = base[CLASS_SETTLEMENT] * ef
        if is_coastal:
            probs[CLASS_PORT] = base[CLASS_PORT] * ef * np.sqrt(self.port_factor)
        probs[CLASS_RUIN] = base[CLASS_RUIN] * ef * np.sqrt(self.ruin_factor)

        # Redistribute remainder to empty (dominant for land)
        dynamic_diff = (probs[CLASS_SETTLEMENT] + probs[CLASS_PORT] + probs[CLASS_RUIN]) - \
                       (base[CLASS_SETTLEMENT] + base[CLASS_PORT] + base[CLASS_RUIN])
        probs[CLASS_EMPTY] = max(base[CLASS_EMPTY] - dynamic_diff, 0.02)

        return probs

    # ── Observation helpers ───────────────────────────────────────────

    def _get_observation_counts(self, seed_idx, y, x):
        """
        Get terrain class counts from observations.
        Returns array of length NUM_CLASSES, or None if no observations.
        """
        if seed_idx not in self.observations:
            return None
        obs_list = self.observations[seed_idx].get((y, x))
        if not obs_list:
            return None

        counts = np.zeros(NUM_CLASSES)
        for terrain in obs_list:
            cls = classify_cell(terrain)
            counts[cls] += 1
        return counts

    def _laplace_smooth(self, counts, alpha=0.5):
        """Laplace-smooth observation counts into a probability distribution."""
        total = counts.sum() + NUM_CLASSES * alpha
        return (counts + alpha) / total

    # ── Probability helpers ───────────────────────────────────────────

    def _one_hot(self, class_idx, confidence=0.98):
        """Create a near-one-hot probability vector."""
        probs = np.full(NUM_CLASSES, (1 - confidence) / (NUM_CLASSES - 1))
        probs[class_idx] = confidence
        return probs

    def _apply_floor(self, probs, floor=None):
        """Enforce minimum probability floor and renormalize."""
        if floor is None:
            floor = PROB_FLOOR
        probs = np.maximum(probs, floor)
        probs /= probs.sum()
        return probs
