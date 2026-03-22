"""
Train a softmax neural network on past round ground truth data.

Uses same feature extraction as ml_train.py but replaces 6 independent XGBoost
regressors with a single NN that outputs softmax probabilities.

Key advantages over XGBoost:
  - Softmax output guarantees sum-to-1 (no post-hoc normalization)
  - Cross-entropy loss aligns with KL divergence scoring
  - Shared hidden layers learn class correlations

Usage:
  python nn_train.py              # train on all completed rounds
  python nn_train.py --cv         # leave-one-round-out CV with alpha sweep
"""
import argparse
import json
import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

from api_client import AstarClient
from ml_train import (
    collect_round_data, extract_features_and_targets,
    FEATURE_NAMES, ROUND_DATA_DIR,
)
from backtest import compute_score
from config import NUM_CLASSES


class ProbNet(nn.Module):
    def __init__(self, n_features, n_classes=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(n_features),
            nn.Linear(n_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        logits = self.net(x)
        return torch.softmax(logits, dim=-1)


def train_nn(X, Y, W, n_epochs=80, lr=1e-3, batch_size=2048):
    """Train softmax NN. Returns (model, scaler)."""
    n_features = X.shape[1]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Convert to tensors
    X_t = torch.tensor(X_scaled, dtype=torch.float32)
    Y_t = torch.tensor(Y, dtype=torch.float32)
    W_t = torch.tensor(W, dtype=torch.float32)

    dataset = TensorDataset(X_t, Y_t, W_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = ProbNet(n_features, NUM_CLASSES)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        for X_batch, Y_batch, W_batch in loader:
            optimizer.zero_grad()
            pred = model(X_batch)
            # Weighted cross-entropy (aligns with KL divergence)
            pred_clamped = pred.clamp(min=1e-8)
            ce = -torch.sum(Y_batch * torch.log(pred_clamped), dim=-1)
            loss = torch.mean(W_batch * ce)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / n_batches
        scheduler.step(avg_loss)

        if (epoch + 1) % 20 == 0:
            print(f"    Epoch {epoch+1}/{n_epochs}: loss={avg_loss:.4f}")

    model.eval()
    return model, scaler


def save_nn_model(model, scaler, trained_rounds, path="nn_model.pkl"):
    """Save NN model + scaler."""
    with open(path, "wb") as f:
        pickle.dump({
            "model_state": model.state_dict(),
            "n_features": len(FEATURE_NAMES),
            "scaler": scaler,
            "feature_names": FEATURE_NAMES,
            "type": "nn_softmax",
            "trained_rounds": trained_rounds,
        }, f)
    print(f"Saved NN model to {path}")


def run_cv(client, completed_rounds):
    """Leave-one-round-out CV with alpha sweep."""
    ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # Pre-collect all round data
    round_data = {}
    for r in completed_rounds:
        rn = r["round_number"]
        obs_path = os.path.join(ROUND_DATA_DIR, r["id"], "observations.json")
        if not os.path.exists(obs_path):
            continue
        print(f"  Loading R{rn}...")
        result = collect_round_data(client, r)
        analyses, gts = result[0], result[1]
        if gts is None:
            continue
        round_data[rn] = {
            "round": r, "analyses": analyses, "gts": gts,
            "h_preds": result[2], "cal": result[3],
            "sett_round": result[4], "sett_spatial": result[5],
        }

    cv_results = {}

    for holdout_rn, holdout in round_data.items():
        print(f"\n--- Fold: holdout R{holdout_rn} ---")

        # Train data
        train_X, train_Y, train_W = [], [], []
        for rn, rd in round_data.items():
            if rn == holdout_rn:
                continue
            X, Y, W = extract_features_and_targets(
                rd["analyses"], rd["gts"], rd["h_preds"], rd["cal"],
                rd.get("sett_round"), rd.get("sett_spatial"))
            train_X.append(X)
            train_Y.append(Y)
            train_W.append(W)

        X_tr = np.concatenate(train_X)
        Y_tr = np.concatenate(train_Y)
        W_tr = np.concatenate(train_W)
        print(f"  Training NN on {len(X_tr)} samples")

        model, scaler = train_nn(X_tr, Y_tr, W_tr, n_epochs=60)

        # Predict on holdout
        holdout_X, holdout_Y, holdout_W = extract_features_and_targets(
            holdout["analyses"], holdout["gts"], holdout["h_preds"], holdout["cal"],
            holdout.get("sett_round"), holdout.get("sett_spatial"))

        # Get per-seed NN predictions
        heuristic_scores = []
        alpha_scores = {a: [] for a in ALPHAS}

        for seed_idx, gt in enumerate(holdout["gts"]):
            if gt is None:
                continue
            analysis = holdout["analyses"][seed_idx]
            H, W_map = analysis["H"], analysis["W"]
            grid = analysis["grid"]
            h_pred = holdout["h_preds"][seed_idx] if holdout["h_preds"] else None

            if h_pred is not None:
                h_score, _, _ = compute_score(h_pred, gt)
                heuristic_scores.append(h_score)

            # Build NN prediction for this seed
            # Extract features for dynamic cells (same as ml_train extraction)
            from config import OCEAN, MOUNTAIN
            nn_pred = np.zeros((H, W_map, NUM_CLASSES))
            cells = []
            feats = []

            for y in range(H):
                for x in range(W_map):
                    initial = grid[y, x]
                    if initial == OCEAN:
                        nn_pred[y, x, 0] = 0.98
                        nn_pred[y, x, 1:] = 0.004
                        continue
                    if initial == MOUNTAIN:
                        nn_pred[y, x, 5] = 0.98
                        nn_pred[y, x, :5] = 0.004
                        continue
                    cells.append((y, x))

            # Use the full extraction pipeline to get features
            seed_X, _, _ = extract_features_and_targets(
                [analysis], [gt], {0: h_pred} if h_pred is not None else None,
                holdout["cal"], holdout.get("sett_round"),
                {0: holdout.get("sett_spatial", {}).get(seed_idx)} if holdout.get("sett_spatial") else None,
            )

            if len(seed_X) > 0:
                X_scaled = scaler.transform(seed_X)
                with torch.no_grad():
                    preds = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()

                # Map back to grid (only cells that passed entropy filter)
                # We need to match cells... this is tricky. Use a different approach.
                # Just build full prediction from all dynamic cells
                pass

            # Simpler approach: build NN prediction cell by cell
            # Reuse the same feature extraction but for ALL dynamic cells
            from config import PLAINS, EMPTY, FOREST, SETTLEMENT, PORT
            from map_analysis import analyze_initial_state
            from ml_train import get_calibration_features

            dist = analysis["dist_to_settlement"]
            is_coastal = analysis["is_coastal"]
            adj_forests = analysis["adjacent_forests"]
            sett_density = analysis["settlement_density"]
            cal = holdout["cal"]
            n_sett = len([s for s in analysis["settlements"] if s.get("alive", True)])

            cells = []
            feats = []
            for y in range(H):
                for x in range(W_map):
                    initial = grid[y, x]
                    if initial == OCEAN:
                        nn_pred[y, x, 0] = 0.98
                        nn_pred[y, x, 1:] = 0.004
                        continue
                    if initial == MOUNTAIN:
                        nn_pred[y, x, 5] = 0.98
                        nn_pred[y, x, :5] = 0.004
                        continue

                    d = int(dist[y, x])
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
                    feat.extend([ef_at_d, fef_at_d,
                        (1 if is_coastal[y, x] else 0) * cal.get("port_factor", 1.0),
                        (1 if initial == FOREST else 0) * fef_at_d])
                    sr = holdout.get("sett_round") or {}
                    feat.extend([sr.get("sett_avg_food", 0.5), sr.get("sett_avg_pop", 1.0),
                        sr.get("sett_avg_wealth", 0.0), sr.get("sett_avg_defense", 1.0),
                        sr.get("sett_faction_count", 1), sr.get("sett_port_ratio", 0.0)])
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
                    # Faction conflict
                    if sp is not None:
                        feat.extend([sp["same_faction_r5"][y, x], sp["rival_faction_r5"][y, x], sp["faction_boundary_dist"][y, x]])
                    else:
                        feat.extend([0.0, 0.0, 20.0])
                    # Food/resource
                    if sp is not None:
                        feat.extend([sp["nearest_food_deficit"][y, x], sp["nearest_sett_wealth"][y, x],
                            sp["nearest_sett_defense"][y, x], sp["avg_defense_r5"][y, x]])
                    else:
                        feat.extend([0.0, 0.0, 1.0, 1.0])
                    # Port/trade
                    feat.extend([
                        float(analysis.get("port_count_r7", np.zeros((H, W_map)))[y, x]) if "port_count_r7" in analysis else 0.0,
                        min(float(analysis.get("dist_to_port", np.full((H, W_map), 20))[y, x]), 20.0) if "dist_to_port" in analysis else 20.0,
                        sp["max_wealth_r5"][y, x] if sp is not None else 0.0,
                    ])
                    # Terrain diversity
                    feat.extend([
                        float(analysis.get("terrain_entropy_r3", np.zeros((H, W_map)))[y, x]) if "terrain_entropy_r3" in analysis else 0.0,
                        float(analysis.get("forest_cluster_size", np.zeros((H, W_map)))[y, x]) if "forest_cluster_size" in analysis else 0.0,
                    ])
                    # Heuristic stacking
                    if h_pred is not None:
                        feat.extend(h_pred[y, x].tolist())
                    else:
                        feat.extend([1/6] * 6)
                    cells.append((y, x))
                    feats.append(feat)

            if feats:
                X_nn = np.array(feats)
                X_scaled = scaler.transform(X_nn)
                with torch.no_grad():
                    preds = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
                for i, (y, x) in enumerate(cells):
                    nn_pred[y, x] = preds[i]

            nn_pred = np.maximum(nn_pred, 0.01)
            nn_pred /= nn_pred.sum(axis=-1, keepdims=True)

            if h_pred is not None:
                for alpha in ALPHAS:
                    ens = alpha * nn_pred + (1 - alpha) * h_pred
                    ens = np.maximum(ens, 0.01)
                    ens /= ens.sum(axis=-1, keepdims=True)
                    s, _, _ = compute_score(ens, gt)
                    alpha_scores[alpha].append(s)

        avg_h = np.mean(heuristic_scores) if heuristic_scores else 0
        best_alpha = max(ALPHAS, key=lambda a: np.mean(alpha_scores[a]) if alpha_scores[a] else 0)
        best_score = np.mean(alpha_scores[best_alpha]) if alpha_scores[best_alpha] else 0
        print(f"  R{holdout_rn}: Heur={avg_h:.1f}  Best=a{best_alpha:.1f}({best_score:.1f})  delta={best_score-avg_h:+.1f}")
        cv_results[holdout_rn] = {
            "heuristic": avg_h,
            "alphas": {a: np.mean(alpha_scores[a]) if alpha_scores[a] else 0 for a in ALPHAS},
        }

    # Summary
    print(f"\n{'='*60}")
    print("NN CV SUMMARY — ALPHA SWEEP")
    print(f"{'='*60}")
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

    best_alpha = max(ALPHAS, key=lambda a: avg_by_alpha[a])
    print(f"\nOptimal alpha: {best_alpha:.1f} (avg score: {avg_by_alpha[best_alpha]:.2f})")
    print(f"Heuristic-only avg: {np.mean(all_h):.2f}")
    print(f"Improvement: {avg_by_alpha[best_alpha] - np.mean(all_h):+.2f}")


def main(cv=False):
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
        print(f"\nProcessing R{rn}...")
        result = collect_round_data(client, r)
        analyses, gts = result[0], result[1]
        if gts is None:
            print(f"  No ground truth, skipping")
            continue
        X, Y, W = extract_features_and_targets(
            analyses, gts, result[2], result[3], result[4], result[5])
        print(f"  {len(X)} samples")
        all_X.append(X)
        all_Y.append(Y)
        all_W.append(W)

    X_train = np.concatenate(all_X)
    Y_train = np.concatenate(all_Y)
    W_train = np.concatenate(all_W)
    print(f"\nTotal: {len(X_train)} training samples, {X_train.shape[1]} features")

    print("\nTraining softmax NN...")
    model, scaler = train_nn(X_train, Y_train, W_train, n_epochs=80)

    trained_round_ids = [r["id"] for r in completed]
    save_nn_model(model, scaler, trained_round_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", action="store_true", help="Run leave-one-round-out CV")
    args = parser.parse_args()
    main(args.cv)
