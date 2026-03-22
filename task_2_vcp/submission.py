import numpy as np
import time
from config import NUM_CLASSES, PROB_FLOOR


def validate_prediction(prediction, height, width):
    """
    Validate a prediction tensor before submission.
    Returns (is_valid, error_message).
    """
    if prediction.shape != (height, width, NUM_CLASSES):
        return False, f"Wrong shape: expected ({height}, {width}, {NUM_CLASSES}), got {prediction.shape}"

    if np.any(prediction < 0):
        return False, "Negative probabilities found"

    sums = prediction.sum(axis=-1)
    if not np.allclose(sums, 1.0, atol=0.01):
        worst = np.unravel_index(np.argmax(np.abs(sums - 1.0)), sums.shape)
        return False, f"Probabilities don't sum to 1.0 at cell {worst}: sum={sums[worst]:.4f}"

    if np.any(prediction < PROB_FLOOR - 0.001):
        return False, f"Probabilities below floor {PROB_FLOOR} found"

    return True, "OK"


def submit_all_seeds(client, round_id, predictions, num_seeds=5):
    """
    Submit predictions for all seeds.
    predictions: dict or list of np.arrays, indexed by seed_index.
    """
    results = []
    for seed_idx in range(num_seeds):
        pred = predictions[seed_idx]

        # Validate
        H, W = pred.shape[0], pred.shape[1]
        valid, msg = validate_prediction(pred, H, W)
        if not valid:
            print(f"  ERROR seed {seed_idx}: {msg}")
            results.append({"seed_index": seed_idx, "status": "validation_error", "error": msg})
            continue

        # Submit
        resp = client.submit(round_id, seed_idx, pred)
        results.append(resp)

        # Rate limit between submissions
        if seed_idx < num_seeds - 1:
            time.sleep(0.6)

    return results
