"""
Neural network predictor with heuristic stacking and ensemble blending.
Uses softmax NN trained on past round ground truth.
Falls back to heuristic Predictor if no model file exists.
"""
import os
import pickle
import numpy as np
import torch
from config import (
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    NUM_CLASSES, PROB_FLOOR,
)
from predictor import Predictor
from settlement_features import extract_round_level_features, extract_spatial_features
from nn_train import ProbNet


MODEL_PATH = os.path.join(os.path.dirname(__file__), "nn_model.pkl")


class NNPredictor:
    def __init__(self, model_path=MODEL_PATH, alpha=0.8):
        self.alpha = alpha
        self.model = None
        self.scaler = None

        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                data = pickle.load(f)
            n_features = data["n_features"]
            self.model = ProbNet(n_features, NUM_CLASSES)
            self.model.load_state_dict(data["model_state"])
            self.model.eval()
            self.scaler = data["scaler"]
            self.feature_names = data["feature_names"]
            model_type = data.get("type", "unknown")
            print(f"  NN model loaded ({n_features} features, type={model_type}, alpha={alpha})")
        else:
            print(f"  No NN model at {model_path}, using pure heuristic")

        self._heuristic = Predictor()
        self._settlement_obs = []

    def add_observation(self, seed_idx, viewport_x, viewport_y, grid_data, settlements=None):
        self._heuristic.add_observation(seed_idx, viewport_x, viewport_y, grid_data)
        if settlements:
            self._settlement_obs.append({
                "seed_index": seed_idx,
                "settlements": settlements,
            })

    def calibrate(self, analyses):
        self._heuristic.calibrate(analyses)

    def build_prediction(self, seed_idx, analysis):
        h_pred = self._heuristic.build_prediction(seed_idx, analysis)

        if self.model is None or self.alpha == 0:
            return h_pred

        H, W = analysis["H"], analysis["W"]
        grid = analysis["grid"]
        nn_pred = np.zeros((H, W, NUM_CLASSES))

        # Extract calibration features
        cal = self._get_calibration_features()

        # Settlement features
        sett_round = extract_round_level_features(self._settlement_obs)
        sett_spatial = extract_spatial_features(self._settlement_obs, seed_idx, H, W)

        dist = analysis["dist_to_settlement"]
        is_coastal = analysis["is_coastal"]
        adj_forests = analysis["adjacent_forests"]
        sett_density = analysis["settlement_density"]

        cells = []
        feats = []

        for y in range(H):
            for x in range(W):
                initial = grid[y, x]
                if initial == OCEAN:
                    nn_pred[y, x] = self._one_hot(0, 0.98)
                    continue
                if initial == MOUNTAIN:
                    nn_pred[y, x] = self._one_hot(5, 0.98)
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
                feat.extend([
                    cal.get("survival_factor", 1.0),
                    cal.get("port_factor", 1.0),
                    cal.get("ruin_factor", 1.0),
                ])
                d_key = max(1, min(d, 8))
                ef_at_d = cal.get(f"ef_d{d_key}", 1.0)
                fef_at_d = cal.get(f"fef_d{d_key}", 1.0)
                feat.extend([
                    ef_at_d,
                    fef_at_d,
                    (1 if is_coastal[y, x] else 0) * cal.get("port_factor", 1.0),
                    (1 if initial == FOREST else 0) * fef_at_d,
                ])
                # Settlement round-level (6)
                feat.extend([
                    sett_round.get("sett_avg_food", 0.5),
                    sett_round.get("sett_avg_pop", 1.0),
                    sett_round.get("sett_avg_wealth", 0.0),
                    sett_round.get("sett_avg_defense", 1.0),
                    sett_round.get("sett_faction_count", 1),
                    sett_round.get("sett_port_ratio", 0.0),
                ])
                # Settlement spatial (5)
                nf = sett_spatial["nearest_sett_food"][y, x]
                np_ = sett_spatial["nearest_sett_pop"][y, x]
                fd = sett_spatial["local_faction_diversity"][y, x]
                feat.extend([nf, np_, fd,
                    sett_spatial["local_avg_food_r5"][y, x],
                    sett_spatial["local_sett_count_r5"][y, x]])
                # Settlement interaction (3)
                feat.extend([
                    nf * ef_at_d,
                    fd * (1 if is_coastal[y, x] else 0),
                    np_ * (1.0 / max(d, 1)),
                ])
                # Faction conflict (3)
                feat.extend([
                    sett_spatial["same_faction_r5"][y, x],
                    sett_spatial["rival_faction_r5"][y, x],
                    sett_spatial["faction_boundary_dist"][y, x],
                ])
                # Food/resource (4)
                feat.extend([
                    sett_spatial["nearest_food_deficit"][y, x],
                    sett_spatial["nearest_sett_wealth"][y, x],
                    sett_spatial["nearest_sett_defense"][y, x],
                    sett_spatial["avg_defense_r5"][y, x],
                ])
                # Port/trade (3)
                feat.extend([
                    float(analysis.get("port_count_r7", np.zeros((H, W)))[y, x]),
                    min(float(analysis.get("dist_to_port", np.full((H, W), 20))[y, x]), 20.0),
                    sett_spatial["max_wealth_r5"][y, x],
                ])
                # Terrain diversity (2)
                feat.extend([
                    float(analysis.get("terrain_entropy_r3", np.zeros((H, W)))[y, x]),
                    float(analysis.get("forest_cluster_size", np.zeros((H, W)))[y, x]),
                ])
                # Heuristic stacking (6)
                feat.extend(h_pred[y, x].tolist())

                cells.append((y, x))
                feats.append(feat)

        if feats:
            X = np.array(feats)
            X_scaled = self.scaler.transform(X)
            with torch.no_grad():
                preds = self.model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
            for i, (y, x) in enumerate(cells):
                nn_pred[y, x] = preds[i]

        nn_pred = np.maximum(nn_pred, PROB_FLOOR)
        nn_pred /= nn_pred.sum(axis=-1, keepdims=True)

        # Ensemble blend
        final = self.alpha * nn_pred + (1 - self.alpha) * h_pred
        final = np.maximum(final, PROB_FLOOR)
        final /= final.sum(axis=-1, keepdims=True)

        return final

    def _get_calibration_features(self):
        p = self._heuristic
        cal = {}
        for d in range(1, 9):
            cal[f"ef_d{d}"] = p.expansion_per_dist.get(d, p._get_ef(d))
        for d in range(1, 9):
            cal[f"fef_d{d}"] = p.forest_expansion_per_dist.get(d, cal[f"ef_d{d}"])
        cal["survival_factor"] = p.survival_factor
        cal["port_factor"] = p.port_factor
        cal["ruin_factor"] = p.ruin_factor
        return cal

    def _one_hot(self, class_idx, confidence=0.98):
        probs = np.full(NUM_CLASSES, (1 - confidence) / (NUM_CLASSES - 1))
        probs[class_idx] = confidence
        probs = np.maximum(probs, PROB_FLOOR)
        probs /= probs.sum()
        return probs
