"""
Train XGBoost ML model on past round ground truth data with heuristic stacking.

Features:
  - 5 terrain one-hots + spatial features (dist, coastal, adj_forests, density)
  - 8 per-distance expansion factors + 8 forest-specific expansion factors
  - survival_factor, port_factor, ruin_factor
  - 6 heuristic prediction probabilities (stacking)

Usage:
  export ASTAR_TOKEN="your_jwt_token"
  python ml_train.py              # train on all completed rounds
  python ml_train.py --cv         # leave-one-round-out cross-validation
"""
import argparse
import gc
import json
import os
import pickle
import numpy as np
import xgboost as xgb
from api_client import AstarClient
from map_analysis import analyze_initial_state
from predictor import Predictor
from backtest import compute_score
from settlement_features import extract_round_level_features, extract_spatial_features
from config import (
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    NUM_CLASSES,
)

ROUND_DATA_DIR = "data/rounds"

FEATURE_NAMES = [
    # Terrain one-hots (5)
    "is_plains", "is_empty", "is_forest", "is_settlement", "is_port",
    # Spatial (6)
    "dist_raw", "dist_capped", "is_coastal", "adj_forests", "sett_density", "n_settlements",
    # Round-level calibration (19)
    "ef_d1", "ef_d2", "ef_d3", "ef_d4", "ef_d5", "ef_d6", "ef_d7", "ef_d8",
    "fef_d1", "fef_d2", "fef_d3", "fef_d4", "fef_d5", "fef_d6", "fef_d7", "fef_d8",
    "survival_factor", "port_factor", "ruin_factor",
    # Interaction features (4)
    "ef_at_dist", "fef_at_dist", "coastal_x_pf", "forest_x_ef",
    # Settlement round-level (6)
    "sett_avg_food", "sett_avg_pop", "sett_avg_wealth", "sett_avg_defense",
    "sett_faction_count", "sett_port_ratio",
    # Settlement spatial (5)
    "nearest_sett_food", "nearest_sett_pop", "local_faction_diversity",
    "local_avg_food_r5", "local_sett_count_r5",
    # Settlement interaction (3)
    "food_x_ef_at_dist", "faction_div_x_coastal", "pop_x_dist_inv",
    # NEW: Faction conflict (3)
    "same_faction_r5", "rival_faction_r5", "faction_boundary_dist",
    # NEW: Food/resource signals (4)
    "nearest_food_deficit", "nearest_sett_wealth", "nearest_sett_defense", "avg_defense_r5",
    # NEW: Port/trade (3)
    "port_count_r7", "dist_to_port", "max_wealth_r5",
    # NEW: Terrain diversity (2)
    "terrain_entropy_r3", "forest_cluster_size",
    # Heuristic stacking (6)
    "h_empty", "h_settlement", "h_port", "h_ruin", "h_forest", "h_mountain",
]


def load_or_fetch_round(client, round_id):
    """Load round detail from disk or fetch from API."""
    detail_path = os.path.join(ROUND_DATA_DIR, round_id, "round_detail.json")
    if os.path.exists(detail_path):
        with open(detail_path) as f:
            return json.load(f)
    return client.get_round_detail(round_id)


def get_heuristic_predictions(round_id, analyses):
    """
    Run heuristic predictor for a round using saved observations.
    Returns (predictor, {seed_idx: H×W×6 prediction}, observations_list) or (None, None, None).
    """
    obs_path = os.path.join(ROUND_DATA_DIR, round_id, "observations.json")
    if not os.path.exists(obs_path):
        return None, None, None

    with open(obs_path) as f:
        observations = json.load(f)

    predictor = Predictor()
    for obs in observations:
        predictor.add_observation(obs["seed_index"], obs["viewport"]["x"], obs["viewport"]["y"], obs["grid"])
    predictor.calibrate(analyses)

    preds = {}
    for seed_idx in range(len(analyses)):
        preds[seed_idx] = predictor.build_prediction(seed_idx, analyses[seed_idx])

    return predictor, preds, observations


def get_calibration_features(predictor):
    """Extract calibration features dict from a calibrated Predictor."""
    cal = {}
    for d in range(1, 9):
        cal[f"ef_d{d}"] = predictor.expansion_per_dist.get(d, predictor._get_ef(d))
    for d in range(1, 9):
        cal[f"fef_d{d}"] = predictor.forest_expansion_per_dist.get(d, cal[f"ef_d{d}"])
    cal["survival_factor"] = predictor.survival_factor
    cal["port_factor"] = predictor.port_factor
    cal["ruin_factor"] = predictor.ruin_factor
    return cal


def extract_features_and_targets(analyses, ground_truths, heuristic_preds, cal,
                                  sett_round_feats=None, sett_spatial_feats=None):
    """
    Extract per-cell features and GT targets for training.
    Returns (X, Y, weights) where weights = entropy per cell.
    """
    X_rows = []
    Y_rows = []
    W_rows = []

    for seed_idx, gt in enumerate(ground_truths):
        if gt is None or seed_idx >= len(analyses):
            continue

        grid = analyses[seed_idx]["grid"]
        H, W = analyses[seed_idx]["H"], analyses[seed_idx]["W"]
        dist = analyses[seed_idx]["dist_to_settlement"]
        is_coastal = analyses[seed_idx]["is_coastal"]
        adj_forests = analyses[seed_idx]["adjacent_forests"]
        sett_density = analyses[seed_idx]["settlement_density"]

        gt_clipped = np.clip(gt, 1e-10, 1.0)
        entropy = -np.sum(gt * np.log(gt_clipped), axis=-1)

        h_pred = heuristic_preds.get(seed_idx) if heuristic_preds else None

        for y in range(H):
            for x in range(W):
                initial = grid[y, x]
                if initial in (OCEAN, MOUNTAIN):
                    continue
                if entropy[y, x] < 0.05:
                    continue

                # Terrain one-hots
                feat = [
                    1 if initial == PLAINS else 0,
                    1 if initial == EMPTY else 0,
                    1 if initial == FOREST else 0,
                    1 if initial == SETTLEMENT else 0,
                    1 if initial == PORT else 0,
                ]
                # Spatial
                d = int(dist[y, x])
                n_settlements = len([s for s in analyses[seed_idx]["settlements"] if s.get("alive", True)])
                feat.extend([
                    d,
                    min(d, 10),
                    1 if is_coastal[y, x] else 0,
                    int(adj_forests[y, x]),
                    float(sett_density[y, x]),
                    n_settlements,
                ])
                # Calibration (per-distance expansion + forest expansion + factors)
                for dd in range(1, 9):
                    feat.append(cal.get(f"ef_d{dd}", 1.0))
                for dd in range(1, 9):
                    feat.append(cal.get(f"fef_d{dd}", 1.0))
                feat.extend([
                    cal.get("survival_factor", 1.0),
                    cal.get("port_factor", 1.0),
                    cal.get("ruin_factor", 1.0),
                ])
                # Interaction features
                d_key = max(1, min(d, 8))
                ef_at_d = cal.get(f"ef_d{d_key}", 1.0)
                fef_at_d = cal.get(f"fef_d{d_key}", 1.0)
                feat.extend([
                    ef_at_d,                                     # expansion factor at this cell's distance
                    fef_at_d,                                    # forest expansion at this cell's distance
                    (1 if is_coastal[y, x] else 0) * cal.get("port_factor", 1.0),  # coastal × port_factor
                    (1 if initial == FOREST else 0) * fef_at_d,  # is_forest × forest expansion
                ])
                # Settlement round-level features (6)
                sr = sett_round_feats or {}
                feat.extend([
                    sr.get("sett_avg_food", 0.5),
                    sr.get("sett_avg_pop", 1.0),
                    sr.get("sett_avg_wealth", 0.0),
                    sr.get("sett_avg_defense", 1.0),
                    sr.get("sett_faction_count", 1),
                    sr.get("sett_port_ratio", 0.0),
                ])
                # Settlement spatial features (5)
                sp = sett_spatial_feats.get(seed_idx) if sett_spatial_feats else None
                if sp is not None:
                    nf = sp["nearest_sett_food"][y, x]
                    np_ = sp["nearest_sett_pop"][y, x]
                    fd = sp["local_faction_diversity"][y, x]
                    feat.extend([nf, np_, fd, sp["local_avg_food_r5"][y, x], sp["local_sett_count_r5"][y, x]])
                else:
                    nf, np_, fd = 0.5, 1.0, 0.0
                    feat.extend([0.5, 1.0, 0.0, 0.5, 0.0])
                # Settlement interaction features (3)
                feat.extend([
                    nf * ef_at_d,                              # food × expansion at distance
                    fd * (1 if is_coastal[y, x] else 0),       # faction diversity × coastal
                    np_ * (1.0 / max(d, 1)),                   # pop × inverse distance
                ])
                # NEW: Faction conflict features (3)
                if sp is not None:
                    feat.extend([
                        sp["same_faction_r5"][y, x],
                        sp["rival_faction_r5"][y, x],
                        sp["faction_boundary_dist"][y, x],
                    ])
                else:
                    feat.extend([0.0, 0.0, 20.0])
                # NEW: Food/resource signals (4)
                if sp is not None:
                    feat.extend([
                        sp["nearest_food_deficit"][y, x],
                        sp["nearest_sett_wealth"][y, x],
                        sp["nearest_sett_defense"][y, x],
                        sp["avg_defense_r5"][y, x],
                    ])
                else:
                    feat.extend([0.0, 0.0, 1.0, 1.0])
                # NEW: Port/trade features (3)
                analysis = analyses[seed_idx]
                feat.extend([
                    float(analysis.get("port_count_r7", np.zeros((H, W)))[y, x]) if "port_count_r7" in analysis else 0.0,
                    min(float(analysis.get("dist_to_port", np.full((H, W), 20))[y, x]), 20.0) if "dist_to_port" in analysis else 20.0,
                    sp["max_wealth_r5"][y, x] if sp is not None else 0.0,
                ])
                # NEW: Terrain diversity features (2)
                feat.extend([
                    float(analysis.get("terrain_entropy_r3", np.zeros((H, W)))[y, x]) if "terrain_entropy_r3" in analysis else 0.0,
                    float(analysis.get("forest_cluster_size", np.zeros((H, W)))[y, x]) if "forest_cluster_size" in analysis else 0.0,
                ])
                # Heuristic stacking
                if h_pred is not None:
                    feat.extend(h_pred[y, x].tolist())
                else:
                    feat.extend([1/6] * 6)  # uniform fallback

                X_rows.append(feat)
                Y_rows.append(gt[y, x])  # full 6-class probability vector
                W_rows.append(entropy[y, x])  # weight by entropy

    return np.array(X_rows), np.array(Y_rows), np.array(W_rows)


def train_xgb_model(X, Y, W):
    """Train 6 XGBoost regressors — one per probability class."""
    class_names = ["Empty", "Settl", "Port", "Ruin", "Forest", "Mount"]
    models = []
    for cls in range(NUM_CLASSES):
        model = xgb.XGBRegressor(
            max_depth=6,
            learning_rate=0.03,
            n_estimators=500,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.05,
            reg_lambda=1.0,
            min_child_weight=15,
            random_state=42,
            verbosity=0,
        )
        model.fit(X, Y[:, cls], sample_weight=W, verbose=False)
        models.append(model)
        print(f"    {class_names[cls]} done")
    return models


def collect_round_data(client, r, analyses=None):
    """Fetch ground truth and build features for one round. Returns (analyses, ground_truths, heuristic_preds, cal)."""
    round_id = r["id"]
    detail = load_or_fetch_round(client, round_id)
    if analyses is None:
        analyses = [analyze_initial_state(state) for state in detail["initial_states"]]

    ground_truths = []
    for s in range(detail["seeds_count"]):
        try:
            data = client.get_analysis(round_id, s)
            ground_truths.append(np.array(data["ground_truth"]))
        except Exception as e:
            print(f"    Seed {s}: {e}")
            ground_truths.append(None)

    if all(gt is None for gt in ground_truths):
        return analyses, None, None, None

    predictor, heuristic_preds, raw_obs = get_heuristic_predictions(round_id, analyses)
    if predictor:
        cal = get_calibration_features(predictor)
    else:
        cal = {f"ef_d{d}": 1.0 for d in range(1, 9)}
        cal.update({f"fef_d{d}": 1.0 for d in range(1, 9)})
        cal.update({"survival_factor": 1.0, "port_factor": 1.0, "ruin_factor": 1.0})
        raw_obs = None

    # Settlement features
    sett_round = extract_round_level_features(raw_obs) if raw_obs else None
    sett_spatial = {}
    if raw_obs:
        H = detail["map_height"]
        W = detail["map_width"]
        for seed_idx in range(detail["seeds_count"]):
            sett_spatial[seed_idx] = extract_spatial_features(raw_obs, seed_idx, H, W)

    return analyses, ground_truths, heuristic_preds, cal, sett_round, sett_spatial


def run_cv(client, completed_rounds):
    """Leave-one-round-out cross-validation."""
    print("\n" + "=" * 60)
    print("LEAVE-ONE-ROUND-OUT CROSS-VALIDATION")
    print("=" * 60)

    # Pre-collect all round data
    round_data = {}
    for r in completed_rounds:
        rn = r["round_number"]
        round_id = r["id"]
        obs_path = os.path.join(ROUND_DATA_DIR, round_id, "observations.json")
        if not os.path.exists(obs_path):
            print(f"  R{rn}: no saved observations, skipping CV fold")
            continue

        print(f"  Loading R{rn}...")
        analyses, gts, h_preds, cal, sr, ss = collect_round_data(client, r)
        if gts is None:
            continue
        round_data[rn] = {
            "round": r, "analyses": analyses, "gts": gts,
            "h_preds": h_preds, "cal": cal,
            "sett_round": sr, "sett_spatial": ss,
        }

    ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    cv_results = {}  # {round_number: {"ml": score, "heuristic": score, "alphas": {alpha: score}}}

    for holdout_rn, holdout in round_data.items():
        print(f"\n--- Fold: holdout R{holdout_rn} ---")

        # Train on all other rounds
        train_X, train_Y, train_W = [], [], []
        for rn, rd in round_data.items():
            if rn == holdout_rn:
                continue
            X, Y, W = extract_features_and_targets(rd["analyses"], rd["gts"], rd["h_preds"], rd["cal"],
                                                     rd.get("sett_round"), rd.get("sett_spatial"))
            train_X.append(X)
            train_Y.append(Y)
            train_W.append(W)

        X_tr = np.concatenate(train_X)
        Y_tr = np.concatenate(train_Y)
        W_tr = np.concatenate(train_W)
        n_train_rounds = len(train_X)
        del train_X, train_Y, train_W
        print(f"  Training on {len(X_tr)} samples from {n_train_rounds} rounds")

        models = train_xgb_model(X_tr, Y_tr, W_tr)
        del X_tr, Y_tr, W_tr
        gc.collect()

        # Build full prediction tensors for scoring
        ml_scores = []
        heuristic_scores = []
        alpha_scores = {a: [] for a in ALPHAS}

        for seed_idx, gt in enumerate(holdout["gts"]):
            if gt is None:
                continue
            analysis = holdout["analyses"][seed_idx]
            H, W_map = analysis["H"], analysis["W"]
            grid = analysis["grid"]

            # Build ML prediction
            ml_pred = np.zeros((H, W_map, NUM_CLASSES))
            h_pred = holdout["h_preds"][seed_idx] if holdout["h_preds"] else None

            # Extract features for all dynamic cells and predict
            cells = []
            feats = []
            dist = analysis["dist_to_settlement"]
            is_coastal = analysis["is_coastal"]
            adj_forests = analysis["adjacent_forests"]
            sett_density = analysis["settlement_density"]
            cal = holdout["cal"]

            for y in range(H):
                for x in range(W_map):
                    initial = grid[y, x]
                    if initial == OCEAN:
                        ml_pred[y, x, 0] = 0.98
                        ml_pred[y, x, 1:] = 0.004
                        continue
                    if initial == MOUNTAIN:
                        ml_pred[y, x, 5] = 0.98
                        ml_pred[y, x, :5] = 0.004
                        continue

                    d = int(dist[y, x])
                    n_sett = len([s for s in analysis["settlements"] if s.get("alive", True)])
                    feat = [
                        1 if initial == PLAINS else 0,
                        1 if initial == EMPTY else 0,
                        1 if initial == FOREST else 0,
                        1 if initial == SETTLEMENT else 0,
                        1 if initial == PORT else 0,
                        d, min(d, 10),
                        1 if is_coastal[y, x] else 0,
                        int(adj_forests[y, x]),
                        float(sett_density[y, x]),
                        n_sett,
                    ]
                    for dd in range(1, 9):
                        feat.append(cal.get(f"ef_d{dd}", 1.0))
                    for dd in range(1, 9):
                        feat.append(cal.get(f"fef_d{dd}", 1.0))
                    feat.extend([cal.get("survival_factor", 1.0), cal.get("port_factor", 1.0), cal.get("ruin_factor", 1.0)])
                    d_key = max(1, min(d, 8))
                    ef_at_d = cal.get(f"ef_d{d_key}", 1.0)
                    fef_at_d = cal.get(f"fef_d{d_key}", 1.0)
                    feat.extend([
                        ef_at_d, fef_at_d,
                        (1 if is_coastal[y, x] else 0) * cal.get("port_factor", 1.0),
                        (1 if initial == FOREST else 0) * fef_at_d,
                    ])
                    # Settlement features
                    sr = holdout.get("sett_round") or {}
                    feat.extend([
                        sr.get("sett_avg_food", 0.5), sr.get("sett_avg_pop", 1.0),
                        sr.get("sett_avg_wealth", 0.0), sr.get("sett_avg_defense", 1.0),
                        sr.get("sett_faction_count", 1), sr.get("sett_port_ratio", 0.0),
                    ])
                    sp = holdout.get("sett_spatial", {}).get(seed_idx)
                    if sp is not None:
                        nf = sp["nearest_sett_food"][y, x]
                        np_ = sp["nearest_sett_pop"][y, x]
                        fd = sp["local_faction_diversity"][y, x]
                        feat.extend([nf, np_, fd, sp["local_avg_food_r5"][y, x], sp["local_sett_count_r5"][y, x]])
                    else:
                        nf, np_, fd = 0.5, 1.0, 0.0
                        feat.extend([0.5, 1.0, 0.0, 0.5, 0.0])
                    feat.extend([nf * ef_at_d, fd * (1 if is_coastal[y, x] else 0), np_ * (1.0 / max(d, 1))])
                    # NEW: Faction conflict features (3)
                    if sp is not None:
                        feat.extend([
                            sp["same_faction_r5"][y, x],
                            sp["rival_faction_r5"][y, x],
                            sp["faction_boundary_dist"][y, x],
                        ])
                    else:
                        feat.extend([0.0, 0.0, 20.0])
                    # NEW: Food/resource signals (4)
                    if sp is not None:
                        feat.extend([
                            sp["nearest_food_deficit"][y, x],
                            sp["nearest_sett_wealth"][y, x],
                            sp["nearest_sett_defense"][y, x],
                            sp["avg_defense_r5"][y, x],
                        ])
                    else:
                        feat.extend([0.0, 0.0, 1.0, 1.0])
                    # NEW: Port/trade features (3)
                    cv_analysis = holdout["analyses"][seed_idx]
                    feat.extend([
                        float(cv_analysis.get("port_count_r7", np.zeros((H, W_map)))[y, x]) if "port_count_r7" in cv_analysis else 0.0,
                        min(float(cv_analysis.get("dist_to_port", np.full((H, W_map), 20))[y, x]), 20.0) if "dist_to_port" in cv_analysis else 20.0,
                        sp["max_wealth_r5"][y, x] if sp is not None else 0.0,
                    ])
                    # NEW: Terrain diversity features (2)
                    feat.extend([
                        float(cv_analysis.get("terrain_entropy_r3", np.zeros((H, W_map)))[y, x]) if "terrain_entropy_r3" in cv_analysis else 0.0,
                        float(cv_analysis.get("forest_cluster_size", np.zeros((H, W_map)))[y, x]) if "forest_cluster_size" in cv_analysis else 0.0,
                    ])
                    # Heuristic stacking
                    if h_pred is not None:
                        feat.extend(h_pred[y, x].tolist())
                    else:
                        feat.extend([1/6] * 6)
                    cells.append((y, x))
                    feats.append(feat)

            if feats:
                X_pred = np.array(feats)
                for cls in range(NUM_CLASSES):
                    preds_cls = models[cls].predict(X_pred)
                    for i, (y, x) in enumerate(cells):
                        ml_pred[y, x, cls] = max(preds_cls[i], 0.0)

            # Apply floor + renormalize
            ml_pred = np.maximum(ml_pred, 0.01)
            ml_pred /= ml_pred.sum(axis=-1, keepdims=True)

            ml_score, _, _ = compute_score(ml_pred, gt)
            ml_scores.append(ml_score)

            if h_pred is not None:
                h_score, _, _ = compute_score(h_pred, gt)
                heuristic_scores.append(h_score)

                # Sweep alpha values
                for alpha in ALPHAS:
                    ens_pred = alpha * ml_pred + (1 - alpha) * h_pred
                    ens_pred = np.maximum(ens_pred, 0.01)
                    ens_pred /= ens_pred.sum(axis=-1, keepdims=True)
                    ens_score, _, _ = compute_score(ens_pred, gt)
                    alpha_scores[alpha].append(ens_score)

        avg_ml = np.mean(ml_scores) if ml_scores else 0
        avg_h = np.mean(heuristic_scores) if heuristic_scores else 0
        best_alpha = max(ALPHAS, key=lambda a: np.mean(alpha_scores[a]) if alpha_scores[a] else 0)
        best_score = np.mean(alpha_scores[best_alpha]) if alpha_scores[best_alpha] else 0
        print(f"  R{holdout_rn}: ML={avg_ml:.1f}  Heur={avg_h:.1f}  Best=a{best_alpha:.1f}({best_score:.1f})  delta={best_score-avg_h:+.1f}")
        cv_results[holdout_rn] = {
            "ml": avg_ml, "heuristic": avg_h,
            "alphas": {a: np.mean(alpha_scores[a]) if alpha_scores[a] else 0 for a in ALPHAS},
        }
        del models, ml_scores, heuristic_scores, alpha_scores
        gc.collect()

    # Summary
    print(f"\n{'='*60}")
    print("CV SUMMARY — ALPHA SWEEP")
    print(f"{'='*60}")

    # Header
    header = f"{'Round':>6} {'Heur':>6}"
    for a in ALPHAS:
        header += f" {'a'+str(a):>6}"
    print(header)

    for rn in sorted(cv_results):
        r = cv_results[rn]
        row = f"  R{rn:>3} {r['heuristic']:6.1f}"
        for a in ALPHAS:
            row += f" {r['alphas'][a]:6.1f}"
        print(row)

    # Averages
    avg_row = f"  {'AVG':>4}"
    all_h = [r["heuristic"] for r in cv_results.values()]
    avg_row += f" {np.mean(all_h):6.1f}"
    avg_by_alpha = {}
    for a in ALPHAS:
        vals = [r["alphas"][a] for r in cv_results.values()]
        avg = np.mean(vals)
        avg_by_alpha[a] = avg
        avg_row += f" {avg:6.1f}"
    print(avg_row)

    # Best alpha
    best_alpha = max(ALPHAS, key=lambda a: avg_by_alpha[a])
    print(f"\nOptimal alpha: {best_alpha:.1f} (avg score: {avg_by_alpha[best_alpha]:.2f})")
    print(f"Heuristic-only avg: {np.mean(all_h):.2f}")
    print(f"Improvement: {avg_by_alpha[best_alpha] - np.mean(all_h):+.2f}")


def _find_local_only_rounds():
    """Find rounds with local data that are no longer in the API."""
    import glob
    local_rounds = []
    for detail_path in glob.glob(os.path.join(ROUND_DATA_DIR, "*/round_detail.json")):
        round_id = os.path.basename(os.path.dirname(detail_path))
        with open(detail_path) as f:
            detail = json.load(f)
        local_rounds.append({
            "id": round_id,
            "round_number": detail.get("round_number", 0),
            "status": "completed",
        })
    return local_rounds


def main(exclude_round=None, cv=False):
    client = AstarClient()
    rounds = client.get_rounds()
    completed = sorted([r for r in rounds if r["status"] == "completed"], key=lambda r: r["round_number"])

    print(f"Found {len(completed)} completed rounds")

    if cv:
        run_cv(client, completed)
        return

    # Train on all rounds
    all_X, all_Y, all_W = [], [], []

    for r in completed:
        rn = r["round_number"]
        if exclude_round and rn == exclude_round:
            print(f"  Skipping round {rn} (excluded)")
            continue

        print(f"\nProcessing R{rn}...")
        analyses, gts, h_preds, cal, sr, ss = collect_round_data(client, r)
        if gts is None:
            print(f"  No ground truth, skipping")
            continue

        X, Y, W = extract_features_and_targets(analyses, gts, h_preds, cal, sr, ss)
        print(f"  {len(X)} samples, cal: ef_d1={cal.get('ef_d1',0):.2f} surv={cal.get('survival_factor',0):.2f}")
        all_X.append(X)
        all_Y.append(Y)
        all_W.append(W)

    X_train = np.concatenate(all_X)
    Y_train = np.concatenate(all_Y)
    W_train = np.concatenate(all_W)
    print(f"\nTotal: {len(X_train)} training samples")

    print("\nTraining XGBoost models (6 regressors)...")
    models = train_xgb_model(X_train, Y_train, W_train)

    # Save with round tracking
    trained_round_ids = [r["id"] for r in completed if not (exclude_round and r["round_number"] == exclude_round)]
    model_path = "ml_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "models": models,
            "feature_names": FEATURE_NAMES,
            "type": "xgboost_reg",
            "trained_rounds": trained_round_ids,
        }, f)
    print(f"Saved model to {model_path} (trained on {len(trained_round_ids)} rounds)")

    # Feature importances (averaged across classes)
    print("\nTop 10 features by avg importance:")
    avg_imp = np.mean([m.feature_importances_ for m in models], axis=0)
    top = np.argsort(avg_imp)[::-1][:10]
    for i in top:
        print(f"  {FEATURE_NAMES[i]:20s}: {avg_imp[i]:.4f}")


def load_model_metadata(model_path="ml_model.pkl"):
    """Load model metadata (trained_rounds list) without loading full models."""
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as f:
        data = pickle.load(f)
    return data


def train_on_single_round(client, round_info):
    """Extract training data from one completed round. Returns (X, Y, W, round_id) or None."""
    round_id = round_info["id"]
    rn = round_info["round_number"]
    obs_path = os.path.join(ROUND_DATA_DIR, round_id, "observations.json")
    if not os.path.exists(obs_path):
        print(f"  R{rn}: no observations, skipping")
        return None

    print(f"  Collecting data for R{rn}...")
    result = collect_round_data(client, round_info)
    analyses, gts = result[0], result[1]
    if gts is None:
        print(f"  R{rn}: no ground truth available")
        return None

    h_preds, cal, sr, ss = result[2], result[3], result[4], result[5]
    X, Y, W = extract_features_and_targets(analyses, gts, h_preds, cal, sr, ss)
    print(f"  R{rn}: {len(X)} samples extracted")
    return X, Y, W, round_id


def incremental_train(new_X, new_Y, new_W, new_round_ids, model_path="ml_model.pkl"):
    """Incrementally train existing model with new round data using XGBoost warm-start."""
    if not os.path.exists(model_path):
        print("  No existing model — need full training first")
        return None

    with open(model_path, "rb") as f:
        data = pickle.load(f)

    existing_models = data["models"]
    trained_rounds = data.get("trained_rounds", [])
    del data

    class_names = ["Empty", "Settl", "Port", "Ruin", "Forest", "Mount"]
    updated_models = []

    for cls in range(NUM_CLASSES):
        model = xgb.XGBRegressor(
            max_depth=6,
            learning_rate=0.03,
            n_estimators=100,  # fewer additional trees for incremental
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.05,
            reg_lambda=1.0,
            min_child_weight=15,
            random_state=42,
            verbosity=0,
        )
        model.fit(
            new_X, new_Y[:, cls],
            sample_weight=new_W,
            xgb_model=existing_models[cls].get_booster(),
            verbose=False,
        )
        updated_models.append(model)
        print(f"    {class_names[cls]} done")

    # Save with updated round list
    trained_rounds = trained_rounds + new_round_ids
    with open(model_path, "wb") as f:
        pickle.dump({
            "models": updated_models,
            "feature_names": FEATURE_NAMES,
            "type": "xgboost_reg",
            "trained_rounds": trained_rounds,
        }, f)
    del existing_models
    gc.collect()
    print(f"  Saved incrementally updated model ({len(trained_rounds)} rounds total)")
    return updated_models


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude-round", type=int, default=None)
    parser.add_argument("--cv", action="store_true", help="Run leave-one-round-out CV")
    args = parser.parse_args()
    main(args.exclude_round, args.cv)
